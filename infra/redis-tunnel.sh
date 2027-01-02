#!/usr/bin/env bash
# Keep the Redis tunnel up across outages of any length.
#
# Run directly under supervisord, `ssh -N` exits the instant the far end is
# unreachable. supervisord counts that as a failed start, and `startretries`
# is a budget: 100 immediate exits is about two minutes of resilience, after
# which the program is marked FATAL and NEVER retried again. On 2026-10-24 a
# network blip did exactly that, and throughput was zero for 22 hours while
# the worker sat healthy with nothing to read.
#
# A wrapper fixes it structurally. supervisord sees one long-running process
# that does not exit, so there is no retry budget to exhaust, and the sleep
# between attempts means a six-hour outage costs six hours rather than the
# tunnel permanently.
#
# Backoff is capped rather than exponential without limit: once the network
# returns, the tunnel should come back within a minute, not after a doubling
# chain has grown to an hour.
set -uo pipefail

HOST=${TUNNEL_HOST:-xblock@178.105.48.14}
KEY=${TUNNEL_KEY:-/home/aendra/.ssh/xblock-hetzner}
LOCAL_PORT=${TUNNEL_LOCAL_PORT:-6380}      # 6379 is Love's own redis
REMOTE=${TUNNEL_REMOTE:-127.0.0.1:6379}
MIN_BACKOFF=${TUNNEL_MIN_BACKOFF:-5}
MAX_BACKOFF=${TUNNEL_MAX_BACKOFF:-60}

backoff=$MIN_BACKOFF
attempt=0

cleanup() {
    [ -n "${SSH_PID:-}" ] && kill "$SSH_PID" 2>/dev/null
    exit 0
}
trap cleanup TERM INT

while true; do
    attempt=$((attempt + 1))
    echo "[tunnel] attempt $attempt: -L $LOCAL_PORT:$REMOTE $HOST"

    # ExitOnForwardFailure matters: without it ssh happily connects while the
    # forward silently fails, and the worker then talks to whatever else is on
    # the port -- which on this machine is a DIFFERENT redis.
    /usr/bin/ssh -N \
        -i "$KEY" \
        -o IdentitiesOnly=yes \
        -o BatchMode=yes \
        -o ExitOnForwardFailure=yes \
        -o ServerAliveInterval=15 \
        -o ServerAliveCountMax=3 \
        -o StrictHostKeyChecking=accept-new \
        -L "$LOCAL_PORT:$REMOTE" \
        "$HOST" &
    SSH_PID=$!

    # A tunnel that stays up resets the backoff; one that dies immediately
    # should not hammer a host that is clearly unreachable.
    started=$(date +%s)
    wait "$SSH_PID"
    rc=$?
    lived=$(( $(date +%s) - started ))
    unset SSH_PID

    if [ "$lived" -ge 60 ]; then
        echo "[tunnel] ssh exited rc=$rc after ${lived}s; resetting backoff"
        backoff=$MIN_BACKOFF
        attempt=0
    else
        echo "[tunnel] ssh exited rc=$rc after ${lived}s; retrying in ${backoff}s"
    fi

    sleep "$backoff"
    backoff=$(( backoff * 2 ))
    [ "$backoff" -gt "$MAX_BACKOFF" ] && backoff=$MAX_BACKOFF
done
