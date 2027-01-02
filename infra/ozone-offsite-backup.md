# Off-site backup for the Ozone database

Set up 25 November 2026, ahead of the Ozone upgrade that fixes appeals (see
[ozone-appeals-broken-2026-11-25.md](ozone-appeals-broken-2026-11-25.md)).

## Why this was needed

The nightly backup worked. It dumped, it verified itself, it pruned safely. It
had never once put a copy anywhere other than the disk it was protecting.

Every run from 14 September to 25 November ended:

```
ERROR: REMOTE unset -- NO OFFSITE COPY EXISTS. Local dumps share a disk with the database.
```

`pg-backup.sh` already had the whole upload path written and `rsync` installed.
What it did not have was **anywhere to put `REMOTE`**. The cron line passes no
environment and `/opt/xblock/` contained nothing but the script itself, so
`${REMOTE:-}` could never be anything but empty, no matter what was intended.

That is the same shape of failure as the September outage this script was
rewritten to prevent: the mechanism was correct, nothing checked that it was
actually running, and the only record was a log file on the box being backed up.
`PING_URL` is still unset, which is why ten weeks passed.

## What the arrangement is

| | |
|---|---|
| Destination | Cloudflare R2, bucket `xblock-ozone-backups` |
| Tool | `rclone` v1.60.1 (apt); Cloudflare documents v1.59 as the minimum |
| Settings | `/etc/default/xblock-backup`, sourced by the script |
| Credentials | `/root/.config/rclone/rclone.conf`, mode 0600, nowhere else |
| Object layout | `xblock-ozone-backups/<STAMP>/{ozone.dump,ozone_news.dump,globals.sql,SHA256SUMS}` |
| Nightly volume | ~4.3 GB |
| Cost | $0.015/GB-month after 10 GB free; egress free. 14 nights ≈ 60 GB ≈ **$0.75/mo** |

Class A operations: ~43 parts per dump at a 100M chunk size, a handful of
objects a night. Nowhere near the 1,000,000/month free allowance.

## Three deliberate choices

**The upload is verified, not assumed.** A zero exit from `rclone` says the
bytes left the host. It does not say an object of the right size is sitting in
the bucket. The script lists each object back and compares sizes, and only then
logs `offsite copy VERIFIED`. This is the same reasoning as verifying the dump
with `pg_restore -l` instead of trusting `pg_dump`, moved one hop outward.

**A locally-failed set is never uploaded.** If verification fails, the upload is
skipped rather than attempted. A corrupt dump in the bucket overwrites nothing,
but it becomes the *newest* object — and newest is what anyone restoring in a
hurry reaches for.

**The script cannot delete anything in the bucket.** There is no `rclone delete`
and no `--delete`. Retention is R2's job, via a lifecycle rule. This host holds
a write token; if it is ever compromised, the one thing that has to survive is
the backup history, and a script that can prune the bucket is a script an
attacker can prune the bucket with.

Chunk size is pinned at 100M because R2 requires every part of a multipart
upload except the last to be the same size, so adaptive sizing is a risk not
worth taking for a file this size.

## Settings file precedence

`/etc/default/xblock-backup` uses `${VAR:-value}`, so every line is a *default*
and the environment still wins. That keeps the script testable:

```bash
LOCAL_DIR=/tmp/smoke DATABASES=ozone_news KEEP_LOCAL=99 /opt/xblock/pg-backup.sh
```

One catch worth knowing: `${VAR:-value}` substitutes on empty as well as unset,
so `OFFSITE_MODE=` does **not** disable the upload. To run with no offsite step,
bypass the file: `ENV_FILE=/dev/null`.

## Verified on setup

- New script deployed; old one kept as `/opt/xblock/pg-backup.sh.bak-20261125T200810Z`
- Full run against `ozone_news` (12 MB): prune, disk floor, container health
  check, dump, container `pg_restore -l` (197 TOC entries) all pass
- Exits **1** when the offsite step fails, so cron and a future `PING_URL` can
  detect it. Confirmed by running it, not by reading the source
- Real backup directory and the 19 GB of free disk untouched by testing

## Still outstanding

1. **`PING_URL` is empty.** Until it is set, a failed backup is visible only in
   `/var/log/xblock-backup.log` on the host being backed up. This is the single
   highest-value remaining item — it is the reason both previous failures ran
   for weeks. A free healthchecks.io check would close it.
2. **R2 lifecycle rule** to expire objects after ~14-30 days, or storage grows
   by ~129 GB/month.
3. **R2 bucket lock** with an age condition (~7-14 days) so recent backups
   cannot be deleted even with the write token. Note: a bucket cannot be
   emptied while any lock rule exists, and lock rules take precedence over
   lifecycle rules.
4. **A restore has never been tested.** The dumps are verified readable, which
   is not the same as verified restorable.
