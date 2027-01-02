# Appeals have been failing since 16 October 2026 — reports are fine

Investigated 25 November 2026. Read-only: nothing was changed on the host.

**Appeals are 100% broken. Reports are not.** The two were reported together,
but only one of them is failing.

## The fault

`tools.ozone.inbox.appealActionedSubject` — the endpoint the Bluesky client
calls when a user appeals a label — returns **501 MethodNotImplemented** on
every single call.

| Endpoint | Calls | Outcome |
|---|---|---|
| `tools.ozone.inbox.appealActionedSubject` | 201 | **201 × 501.** No successes, ever |
| `com.atproto.moderation.createReport` | 1,705 | 1,655 × 200, 50 × 500 |

The 50 report failures were all on 12–14 September and 8 October. **There have
been none since.** Reports are working: 15 were accepted on 25 November alone.

First failed appeal: **2026-10-16 17:12:04 UTC**. Still failing — six more
today.

## Why

The running Ozone image does not contain the `tools.ozone.inbox` namespace at
all. Its lexicon directory holds `communication`, `hosting`, `moderation`,
`report`, `safelink`, `server`, `set`, `setting`, `signature`, `team` and
`verification` — and no `inbox`.

A live probe on the host separates "not implemented" from "not authorised"
cleanly:

```
POST /xrpc/tools.ozone.inbox.appealActionedSubject  →  {"error":"MethodNotImplemented"}
POST /xrpc/com.atproto.moderation.createReport      →  {"error":"MissingJwt"}
```

The second method exists and is merely asking for a token. The first does not
exist. This is not auth, not TLS, not DNS, not the database.

The dates line up exactly:

| Date | Event |
|---|---|
| **15 Apr 2026** | The running image was built |
| 2 Sep 2026 | Its digest was pinned in `/ozone/compose.yaml` |
| **28 Sep 2026** | Endpoint added upstream — `ozone/mod-inbox: New endpoint for appeals that integrates with queues` (atproto#5459) |
| **16 Oct 2026** | Bluesky's client starts calling it here. Every call 501s |

Note the first two rows. The comment in `compose.yaml` describes the digest as
"ozone:latest as running on 2026-09-02", which is true but easy to misread:
the *image* was already four and a half months old when it was pinned. The pin
is doing exactly what it was built to do — no unreviewed updates to a service
that owns its own schema — and that is precisely why this broke. The tradeoff
was taken deliberately; this is the bill for it.

## What users see

They get an error when they appeal. Nothing reaches the queue, so there is no
backlog entry to find later — the appeal simply never existed.

The handover between the old and new appeal paths is visible in the event
table. Appeals used to arrive as reports carrying `reasonAppeal`:

| Month | Appeals via old `createReport` path | New-endpoint calls (all failed) |
|---|---|---|
| Aug 2026 | 40 | — |
| Sep 2026 | 11 | — |
| Oct 2026 | 15 | ~100, from the 16th |
| **Nov 2026** | **2** | **~100, including 80 on the 23rd** |

Both paths ran during October. By November essentially everything uses the new
endpoint, so essentially every appeal fails. The two that got through in
November were probably older app builds or third-party clients.

**1,417 subjects are currently flagged `appealed`** in
`moderation_subject_status` — the historical backlog, from when appeals worked.

## Fixing it

The fix is to update Ozone. That is not a small bump and should not be done
casually:

- The image is **seven months** behind. Current upstream is
  `@atproto/ozone@0.16.6`, published 24 November 2026.
- Ozone runs kysely migrations at startup. The database is at **32 migrations,
  the newest applied 16 April 2026**. Seven months of schema changes will
  apply in one go, unattended, on a **32 GB** database.
- `/ozone/compose.yaml` pins **one digest shared by both `ozone` and
  `ozone_news`**. Upgrading moves both.

### Do this first

The nightly backup works and verifies itself — a 4.27 GB dump of `ozone` was
taken at 04:23 today and confirmed readable (197 TOC entries). But it ends
every night with:

```
ERROR: REMOTE unset -- NO OFFSITE COPY EXISTS. Local dumps share a disk with the database.
```

`REMOTE` has never been set, so all three retained dumps sit on `/dev/sda1`,
the same disk as the database they protect. Before running seven months of
migrations against a 32 GB database, **set `REMOTE` and get one dump off the
box.** A backup that shares a spindle with its source is not insurance against
the thing most likely to go wrong here.

Disk is also tight: 75 GB total, **18 GB free**, against a 32 GB database and
12 GB of retained dumps.

### Then

1. Bump the digest in `/ozone/compose.yaml` to a current release.
2. `docker compose pull && docker compose up -d`.
3. Watch the migrations run in `docker logs -f ozone`.
4. Confirm the label stream comes back (`com.atproto.label.subscribeLabels`).
5. Verify the fix directly — the probe above should flip from
   `MethodNotImplemented` to `MissingJwt`:

   ```
   curl -s -X POST http://localhost:3000/xrpc/tools.ozone.inbox.appealActionedSubject \
     -H 'Content-Type: application/json' -d '{}'
   ```

That one-line check is the whole test. If it returns `MissingJwt`, appeals
work again.

## Also seen, not urgent

- **14,023 `emitEvent` 500s** — but all on 12–14 September, plus three on
  8 October. That is the migration window, not a live problem. Nothing since.
- 60,464 `404`s, almost all scanner noise hitting `/xrpc/.git` and similar.
- Websocket `ECONNRESET` errors recur in the log. These are subscribers
  dropping mid-write; normal for `subscribeLabels` and not worth chasing.
