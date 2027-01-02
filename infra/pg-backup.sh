#!/usr/bin/env bash
# Nightly Ozone Postgres backup.
#
# Runs ON the Ozone host, from cron:
#   15 4 * * *  /opt/xblock/pg-backup.sh >> /var/log/xblock-backup.log 2>&1
#
# Settings live in /etc/default/xblock-backup, which this script sources. cron
# passes almost no environment, so without that file every ${VAR:-} below falls
# back to its default -- which is precisely how REMOTE stayed empty for weeks.
# There was nowhere to put it.
#
# HISTORY -- read this before changing the ordering below.
#
# The first version of this script took the service down on 14 September 2026.
# Two of its decisions combined into a death spiral:
#
#   1. It verified archives with `pg_restore -l` on the HOST -- but the host
#      deliberately has no postgresql-client (the migration used the container's
#      tools to avoid a version mismatch). So verification failed EVERY night
#      from the first: "pg_restore: command not found". 12 runs, 0 clean.
#
#   2. It only pruned old backups after a clean run. With every run failing,
#      nothing was ever pruned. Twelve 3.8 GB dumps accumulated on an 80 GB disk
#      holding a 34 GB database until Postgres could not write postmaster.pid.
#
# Neither failure was visible: PING_URL was unset, so healthchecks never heard
# about it, and the only symptom was Ozone returning 503 twelve days later.
#
# The fixes, in order of importance:
#   - verify with the container's pg_restore, byte-identical to the server
#   - PRUNE FIRST, before dumping, so accumulation is bounded regardless of
#     whether anything else in this script works
#   - refuse to dump if free disk is below a floor
#   - keep 2 locally, not 7 -- local copies on the same disk as the database
#     are a convenience, not a backup; the offsite copy is the backup
#   - default PING_URL to LABEL_HEALTHCHECKS_URL-style env so failure is heard
#
# OFFSITE (added 25 November 2026)
#
# The line above -- "the offsite copy is the backup" -- was true when written
# and was never wired up. From 14 September to 25 November every single run
# ended with "REMOTE unset -- NO OFFSITE COPY EXISTS", and nobody saw it, for
# exactly the reason the history above gives: PING_URL is STILL unset, so the
# only record of the failure is a log file on the box being backed up.
#
# Destination is Cloudflare R2, via rclone. Three things about that:
#
#   - The upload is VERIFIED after the fact, not assumed. A zero exit from
#     rclone says the bytes left this host; it does not say an object of the
#     right size is sitting in the bucket. So we list it back and compare.
#     Same principle as pg_restore -l, applied one hop further out.
#
#   - R2 multipart requires every part except the last to be the same size, so
#     chunk size is pinned rather than left to adaptive sizing. 100M against a
#     ~4 GB dump is ~43 parts: far under the 10,000-part ceiling, and few
#     enough that Class A operations stay well inside the free tier.
#
#   - Retention offsite is R2's problem, not this script's. A lifecycle rule
#     expires old objects; a bucket lock makes recent ones undeletable. There
#     is deliberately NO `rclone delete` or `--delete` here. This host holds a
#     write token. If it is ever compromised, the one thing that has to survive
#     is the backup history -- and a script that can prune the bucket is a
#     script an attacker can prune the bucket with.
set -uo pipefail

# Settings file. Sourced if present; everything below still has a default.
ENV_FILE="${ENV_FILE:-/etc/default/xblock-backup}"
# shellcheck source=/dev/null
[ -r "$ENV_FILE" ] && . "$ENV_FILE"

DB_CONTAINER="${DB_CONTAINER:-postgres}"
DB_IMAGE="${DB_IMAGE:-postgres:14.11-bookworm}"
DB_USER="${DB_USER:-postgres}"
DATABASES="${DATABASES:-ozone ozone_news}"
LOCAL_DIR="${LOCAL_DIR:-/var/backups/ozone}"
KEEP_LOCAL="${KEEP_LOCAL:-2}"
MIN_FREE_GB="${MIN_FREE_GB:-12}"          # ~3x a compressed dump

# Offsite. OFFSITE_MODE is "rclone", "rsync", or empty for none.
#   rclone: REMOTE is remote:bucket[/prefix], e.g. r2:xblock-ozone-backups
#   rsync:  REMOTE is user@host:/path, e.g. a Hetzner Storage Box
OFFSITE_MODE="${OFFSITE_MODE:-}"
REMOTE="${REMOTE:-}"
SSH_KEY="${SSH_KEY:-/root/.ssh/storagebox}"             # rsync mode only
RCLONE_CONF="${RCLONE_CONF:-/root/.config/rclone/rclone.conf}"
RCLONE_CHUNK="${RCLONE_CHUNK:-100M}"
PING_URL="${PING_URL:-}"

STAMP=$(date -u +%Y-%m-%dT%H%M%SZ)
DEST="$LOCAL_DIR/$STAMP"
FAILED=0

log()  { echo "[$(date -u +%FT%TZ)] $*"; }
fail() { log "ERROR: $*"; FAILED=1; }
finish() {
    if [ -n "$PING_URL" ]; then
        if [ "$FAILED" -eq 0 ]; then curl -fsS -m 15 "$PING_URL" >/dev/null 2>&1
        else curl -fsS -m 15 "$PING_URL/fail" >/dev/null 2>&1; fi
    fi
    log "done (failed=$FAILED)"
    exit "$FAILED"
}

mkdir -p "$LOCAL_DIR" || { echo "cannot create $LOCAL_DIR"; exit 1; }

# -- 1. prune FIRST ---------------------------------------------------------
# Unconditional. If this script is broken in any other way, this still runs,
# so the worst case is "no new backup tonight", never "disk full".
log "pruning to newest $KEEP_LOCAL local backups"
ls -1dt "$LOCAL_DIR"/*/ 2>/dev/null | tail -n +$((KEEP_LOCAL + 1)) | while read -r old; do
    log "  removing $old"; rm -rf "$old"
done

# -- 2. refuse to fill the disk ---------------------------------------------
FREE_GB=$(df -BG --output=avail "$LOCAL_DIR" | tail -1 | tr -dc '0-9')
if [ "${FREE_GB:-0}" -lt "$MIN_FREE_GB" ]; then
    fail "only ${FREE_GB} GB free, need ${MIN_FREE_GB}; NOT dumping (that is how Postgres died last time)"
    finish
fi
log "${FREE_GB} GB free"

if ! docker inspect "$DB_CONTAINER" --format '{{.State.Health.Status}}' 2>/dev/null | grep -q healthy; then
    fail "$DB_CONTAINER is not healthy; not dumping"
    finish
fi

mkdir -p "$DEST" || { fail "cannot create $DEST"; finish; }

# -- 3. dump ----------------------------------------------------------------
log "dumping globals"
docker exec "$DB_CONTAINER" pg_dumpall -U "$DB_USER" --globals-only \
    > "$DEST/globals.sql" 2>"$DEST/globals.err" || fail "pg_dumpall: $(head -c 300 "$DEST/globals.err")"

for DB in $DATABASES; do
    log "dumping $DB"
    if ! docker exec "$DB_CONTAINER" pg_dump -U "$DB_USER" -Fc -Z6 -d "$DB" \
            > "$DEST/$DB.dump" 2>"$DEST/$DB.err"; then
        fail "pg_dump $DB: $(head -c 300 "$DEST/$DB.err")"
        continue
    fi
    log "  $DB dumped: $(stat -c%s "$DEST/$DB.dump") bytes"

    # -- 4. verify with the CONTAINER's pg_restore -------------------------
    # The host has no pg_restore, on purpose. A throwaway container from the
    # same image reads the archive TOC; --network none because it needs no
    # network and should not have any.
    if docker run --rm --network none -v "$DEST:/b:ro" "$DB_IMAGE" \
            pg_restore -l "/b/$DB.dump" > "$DEST/$DB.toc" 2>"$DEST/$DB.tocerr"; then
        ENTRIES=$(wc -l < "$DEST/$DB.toc")
        log "  $DB archive readable: $ENTRIES TOC entries"
        [ "$ENTRIES" -lt 10 ] && fail "$DB TOC implausibly small ($ENTRIES)"
    else
        fail "$DB archive UNREADABLE: $(head -c 300 "$DEST/$DB.tocerr")"
    fi
done

( cd "$DEST" && sha256sum ./*.dump globals.sql > SHA256SUMS 2>/dev/null )

# -- 5. offsite -------------------------------------------------------------
if [ -z "$REMOTE" ] || [ -z "$OFFSITE_MODE" ]; then
    # Loud, because a local-only copy on the database's own disk is not a
    # backup. This line was ignored for twelve days last time, and then for
    # ten weeks after that.
    fail "REMOTE/OFFSITE_MODE unset -- NO OFFSITE COPY EXISTS. Local dumps share a disk with the database. See $ENV_FILE"
elif [ "$FAILED" -ne 0 ]; then
    # Only ship a set that verified locally. Uploading a dump we already know
    # is bad overwrites nothing, but it makes the bucket's newest object a bad
    # one -- and "newest" is what anyone restoring in a hurry reaches for.
    fail "local verification already failed; NOT uploading a set we cannot vouch for"
else
    case "$OFFSITE_MODE" in
    rclone)
        if ! command -v rclone >/dev/null 2>&1; then
            fail "OFFSITE_MODE=rclone but rclone is not installed"
            finish
        fi
        log "uploading to $REMOTE/$STAMP via rclone (chunk=$RCLONE_CHUNK)"
        if rclone --config "$RCLONE_CONF" copy "$DEST" "$REMOTE/$STAMP" \
                --s3-upload-cutoff="$RCLONE_CHUNK" --s3-chunk-size="$RCLONE_CHUNK" \
                --transfers=2 --retries=3 --low-level-retries=10 \
                --contimeout=1m --timeout=10m \
                --stats=5m --stats-one-line 2>&1; then
            log "  rclone reported success; verifying the objects landed"

            # Verification, not assumption. rclone's exit code says the bytes
            # left this host. This says an object of the right size is in the
            # bucket, which is the only claim a restore can be made from.
            UPOK=1
            for f in "$DEST"/*.dump "$DEST/globals.sql" "$DEST/SHA256SUMS"; do
                [ -e "$f" ] || continue
                BASE=$(basename "$f")
                WANT=$(stat -c%s "$f")
                GOT=$(rclone --config "$RCLONE_CONF" lsjson "$REMOTE/$STAMP/$BASE" 2>/dev/null \
                      | sed -n 's/.*"Size":\([0-9]*\).*/\1/p' | head -1)
                if [ -n "$GOT" ] && [ "$GOT" = "$WANT" ]; then
                    log "    $BASE ok ($WANT bytes offsite)"
                else
                    fail "    $BASE MISMATCH: local $WANT, offsite ${GOT:-absent}"
                    UPOK=0
                fi
            done
            [ "$UPOK" -eq 1 ] && log "  offsite copy VERIFIED at $REMOTE/$STAMP"
        else
            fail "rclone upload failed -- local copy retained at $DEST"
        fi
        ;;
    rsync)
        log "uploading to $REMOTE via rsync"
        rsync -az --timeout=1800 \
            -e "ssh -i $SSH_KEY -o BatchMode=yes -o StrictHostKeyChecking=accept-new" \
            "$DEST" "$REMOTE/" && log "  upload ok" || fail "upload failed -- local copy retained"
        ;;
    *)
        fail "unknown OFFSITE_MODE '$OFFSITE_MODE' (expected rclone or rsync)"
        ;;
    esac
fi

finish
