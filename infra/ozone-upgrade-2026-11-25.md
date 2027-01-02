# Ozone upgrade, 25 November 2026 — appeals fixed, one regression caused and fixed

Fixes the fault in [ozone-appeals-broken-2026-11-25.md](ozone-appeals-broken-2026-11-25.md).
Off-site backup set up first: [ozone-offsite-backup.md](ozone-offsite-backup.md).

## Result

**Appeals work again.** The probe flipped exactly as predicted:

```
before:  tools.ozone.inbox.appealActionedSubject -> {"error":"MethodNotImplemented"}
after:   tools.ozone.inbox.appealActionedSubject -> {"error":"MissingJwt","message":"missing jwt"}
         com.atproto.moderation.createReport     -> {"error":"MissingJwt","message":"missing jwt"}
```

Identical responses: the method exists and is simply asking for a token. Confirmed
through the public hostname as well as localhost.

**Not yet observed: a real appeal succeeding.** The only `tools.ozone.inbox`
requests in the log are the two probes above. The endpoint exists and
authenticates; the next genuine appeal is the actual test.

## What moved

| | Before | After |
|---|---|---|
| Image digest | `4473001d2c22…` | `4d88c2f12c0e…` |
| Image built | 2026-04-15 | 2026-10-24 |
| `@atproto/ozone` | (Apr) | 0.10.9 |
| Migrations applied | 32 | **55** |
| `ozone_news` migrations | 32 | 55 |

23 migrations ran in **under 8 minutes** (20:57:39 → 21:05:28), including
`_20260928T000000000Z` (inbox-appeal), which is the fix. The matview swap
completed cleanly — no `_new`/`_old` leftovers. 1,417 `appealed` subjects intact.
Disk went 18 GB → 16 GB free.

### Two corrections to the pre-upgrade analysis

- The earlier note said the jump was to `@atproto/ozone@0.16.6`. **That is the
  npm package version, not the image.** `:latest` bundles 0.10.9. The registry
  offers only `sha-*` commit tags beyond `latest`, so there is no newer
  semver-tagged image to choose.
- `:latest` was built 24 October, so it does **not** contain the three newest
  migrations (`add-report-activity-member-created-index`, `inbox-push-outbox`,
  `index-unrouted-reports`). The run was 23 migrations, not the 26 that `main`
  implies.

One near-miss worth recording: `kysely_migration` holds
`_20240430T211332580Z` while the upstream file is `20240521T211332580Z-member.ts`.
That looks like a rename that would make kysely re-run an applied migration. It
is not — `index.ts` deliberately exports the file under the older identifier:
`export * as _20240430T211332580Z from './20240521T211332580Z-member.js'`.

## The regression this caused, and the fix

The upgrade **stopped labelling for about 13 minutes** and would not have
resumed on its own.

Labels had been running at 390–470/hour. They stopped at **20:55:36**, the
moment `ozone` was stopped, and stayed stopped after it came back because the
worker began failing on every emit:

```
InvalidRequest: Expected one of null, boolean, integer, string, cid, bytes,
array or object value type (got 0.8) at $.modTool.meta.threshold
```

`processor/moderate.py` sent `modTool.meta.threshold` as the float `0.8`. **The
atproto data model has no float type, so this was always malformed** — the April
image simply never validated that field. The October image does, and rejected
all 20 attempts between 21:05:17 and 21:07:44.

Fixed by sending it as a string. `str()` rather than `int(THRESHOLD * 100)`
because the latter silently changes what the number means to anything reading it.
Verified landing correctly:

```
createdAt                 | threshold | jsonb_typeof
2026-11-25T21:08:58.607Z  | 0.8       | string
```

Zero rejections after the worker restart at 21:08:20. Labels resumed at 21:08
and were back to ~5–8/minute by 21:09.

**The lesson is not "the upgrade broke it".** A field that had been invalid for
months looked fine because nothing checked it. The upgrade was the thing that
checked.

## Also changed upstream, and still failing

Wildcard label queries are gone:

```
com.atproto.label.queryLabels?uriPatterns=at://did:plc:.../*
  -> "Support for wildcard label queries is temporarily disabled"
```

Six of these during the window, from a browser, still arriving. Not our bug and
not patchable from here, but **anything that queries labels by `at://did/*` is
now broken** — worth checking whether anything of ours does.

## How it was run

Choices that are worth repeating next time:

- `ozone` was brought up **alone** first; `ozone_news` stayed on the old image so
  a migration failure would be isolated to one database.
- `docker update --restart=no ozone` immediately after start. The compose policy
  is `unless-stopped`, which would otherwise restart the container on a failed
  migration and re-attempt 23 migrations in a loop against a 17 GB table.
- Pre-flight refused to proceed on under 8 GB free, on a newest dump with no
  verified `.toc`, or with a matview `REFRESH` in flight (which would have
  collided with the migration's own `lock_timeout = 5s`).
- The watchdog held a 5 GB disk floor and would have stopped `ozone` itself. This
  database died of a full disk in September.

Backups in hand before starting: the 04:23 dump verified **off-site on Love**,
and a 20:31 dump verified locally. The 20:31 one has no off-site copy — its
upload failed, correctly and loudly, because R2 has no credentials yet.

Rollback digest is recorded in `/ozone/compose.yaml` and in
`/ozone/compose.yaml.bak-20261125T205543Z`. Note that rollback is not clean: the
schema is now at 55 migrations and the April image expects 32.

## Still outstanding

1. **`PING_URL` is still empty** — unchanged and still the highest-value gap.
2. **R2 credentials** — the nightly off-site copy does not exist yet.
3. **Whether anything of ours uses wildcard label queries.**
4. **A restore has still never been tested.**
