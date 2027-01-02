import asyncio
import datetime
import logging
import os

from atproto import AsyncClient
from atproto_client.exceptions import BadRequestError, NetworkError, UnauthorizedError
from dotenv import load_dotenv

from constants import THRESHOLD, threshold_for
from label_values import LABEL_VALUES

load_dotenv()

logger = logging.getLogger("xblock.moderate")

# Prevents concurrent re-auth attempts from stampeding the login endpoint.
_auth_lock = asyncio.Lock()

SESSION_FILE = os.path.join(os.path.dirname(__file__), "session.txt")

_AUTH_ERROR_CODES = {"ExpiredToken", "AuthenticationRequired", "InvalidToken"}

MODEL_NAME = os.getenv("MODEL_NAME", "swin_s3_base_224-xblockm-timm")

# Ozone's own field for "where did this action come from". report.isAutomated is
# denormalised from modTool.meta.isAutomated, so without this Ozone cannot tell
# the labeller's events apart from a human moderator's, its UI cannot filter
# them, and anything reading isAutomated downstream is simply wrong. The model
# name is also in `comment` for readability in the mod log, but that is an
# unstructured string; this is the field designed for it.
MOD_TOOL = {
    "name": "xblock",
    "meta": {
        "isAutomated": True,
        "model": f"howdyaendra/{MODEL_NAME}",
        # String, not the float. The atproto data model has no float type:
        # Ozone validates modTool.meta against it and rejects 0.8 outright
        # ("got 0.8 at $.modTool.meta.threshold"). The pre-October Ozone
        # accepted it only because it did not validate this field, so this
        # was always malformed -- it just never had anything to fail
        # against. str() keeps the exact value; int(THRESHOLD * 100) would
        # silently change what the number means to anything reading it.
        "threshold": str(THRESHOLD),
    },
}


def _make_client() -> AsyncClient:
    c = AsyncClient()
    c.configure_proxy_header("atproto_labeler", "did:plc:newitj5jo3uel7o4mnf3vj2o")
    return c


def _is_auth_error(exc: Exception) -> bool:
    if isinstance(exc, UnauthorizedError):
        return True
    if isinstance(exc, BadRequestError):
        try:
            return exc.response.content.error in _AUTH_ERROR_CODES
        except AttributeError:
            pass
    # Fallback for any wrapped or unexpected exception shape.
    msg = str(exc).lower()
    return any(k in msg for k in ("expiredtoken", "authenticationrequired", "invalidtoken", "401"))


client = _make_client()


async def _fresh_login() -> None:
    global client
    logger.info("Logging in with credentials...")
    # The atproto client caches the expired JWT in _access_jwt/_refresh_jwt and
    # tries to refresh them before any outgoing call, including the credential
    # login itself. Creating a new instance is the only reliable way to start
    # from a clean slate.
    fresh = _make_client()
    await fresh.login(os.environ["BSKY_USERNAME"], os.environ["BSKY_PASSWORD"])
    client = fresh
    with open(SESSION_FILE, "w") as f:
        f.write(client.export_session_string())
    logger.info("Login successful, session saved.")


async def auth_client() -> None:
    """Authenticate on startup. Tries cached session first, falls back to credentials."""
    global client
    async with _auth_lock:
        try:
            with open(SESSION_FILE) as f:
                session_string = f.read().strip()
            if not session_string:
                raise ValueError("empty session file")
            # Always use a fresh client so there are no stale JWTs that would
            # cause the library to attempt a refresh before the session load.
            fresh = _make_client()
            await fresh.login(session_string=session_string)
            await fresh.get_profile(actor=fresh._session.did)
            client = fresh
            logger.info("Resumed session for %s", client._session.did)
        except Exception as e:
            logger.warning("Session load failed (%s), re-authenticating...", e)
            await _fresh_login()


async def _reauth_if_needed(exc: Exception) -> bool:
    """Re-authenticate if the exception looks like an auth failure.
    Returns True if re-auth was attempted (caller should retry), False otherwise."""
    if not _is_auth_error(exc):
        return False
    async with _auth_lock:
        try:
            await _fresh_login()
            return True
        except Exception as reauth_exc:
            logger.error("Re-authentication failed: %s", reauth_exc)
            return False


# Total tries per label, and the base of the exponential backoff between them.
_EMIT_ATTEMPTS = 4
_EMIT_RETRY_BASE = 1.0  # seconds


def _is_transient(exc: Exception) -> bool:
    """Worth retrying: timeouts, dropped connections, rate limits and 5xx."""
    status = getattr(getattr(exc, "response", None), "status_code", None)
    if status is not None:
        return status == 429 or status >= 500
    return isinstance(exc, NetworkError)  # includes InvokeTimeoutError


def _describe(exc: Exception) -> str:
    # str() of an atproto timeout is empty, which is how these failures went
    # unnoticed: the log line read "create_label failed: " and nothing else.
    return f"{type(exc).__name__}: {exc}" if str(exc) else type(exc).__name__


async def create_label(result: dict) -> bool:
    """Publish a post's labels. Returns True only if Ozone accepted them.

    Retrying after a timeout can repeat an event Ozone did receive. That is
    harmless: label rows are unique on (src, uri, cid, val).
    """
    commit = result["commit"]
    uri = f"at://{result['did']}/{commit.get('collection')}/{commit.get('rkey')}"
    reauthed = False
    for attempt in range(1, _EMIT_ATTEMPTS + 1):
        try:
            return await _emit_label(result)
        except Exception as e:
            last = attempt == _EMIT_ATTEMPTS
            if not last and not reauthed and _is_auth_error(e):
                reauthed = True
                if await _reauth_if_needed(e):
                    continue
            elif not last and _is_transient(e):
                wait = _EMIT_RETRY_BASE * 2 ** (attempt - 1)
                logger.warning("create_label attempt %d failed for %s (%s), retrying in %.1fs",
                               attempt, uri, _describe(e), wait)
                await asyncio.sleep(wait)
                continue
            # The URI is logged so that a lost label can be found and replayed.
            logger.error("create_label failed for %s after %d attempt(s): %s",
                         uri, attempt, _describe(e))
            return False
    return False


async def _emit_label(result: dict) -> bool:
    """Send one label event. Returns False if there was nothing to publish."""
    commit = result["commit"]
    uri = f"at://{result['did']}/{commit['collection']}/{commit['rkey']}"
    cid = commit["cid"]

    blob_cids = []
    add_labels = []
    for image in result["image_results"]:
        for label, score in image.get("labels", {}).items():
            if float(score) < threshold_for(label):
                continue
            if label not in LABEL_VALUES:
                # A checkpoint predicting a class the serving side has never
                # heard of. Refuse to invent a label value for it.
                logger.warning(
                    "Model class %r is not in LABEL_VALUES; not publishing. "
                    "Add it there if it should be.", label
                )
                continue
            value = LABEL_VALUES[label]
            if value is None:
                continue
            add_labels.append(value)
            blob_cids.append(image["blob_cid"])

    # Several images in one post can fire the same class; publish each value and
    # each blob once.
    add_labels = list(dict.fromkeys(add_labels))
    blob_cids = list(dict.fromkeys(blob_cids))

    if not add_labels:
        return False

    data = {
        "event": {
            "$type": "tools.ozone.moderation.defs#modEventLabel",
            "createLabelVals": add_labels,
            "negateLabelVals": [],
            "comment": f"model:howdyaendra/{MODEL_NAME}",
        },
        "subject": {
            "$type": "com.atproto.repo.strongRef",
            "uri": uri,
            "cid": cid,
        },
        "createdBy": client._session.did,
        "createdAt": datetime.datetime.now().isoformat(),
        "subjectBlobCids": blob_cids,
        # Top-level, sibling to `event` -- see tools.ozone.moderation.emitEvent.
        "modTool": MOD_TOOL,
    }

    logger.debug("Emitting labels %s for %s", add_labels, uri)
    await client.tools.ozone.moderation.emit_event(data=data)
    return True
