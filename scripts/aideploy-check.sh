#!/usr/bin/env bash
# Uptime check for the OVH AI Deploy app (deploy/aideploy/STEPS.md, DEVLOG §112).
#
#   scripts/aideploy-check.sh <app-id>          state only: never wakes the app
#   scripts/aideploy-check.sh <app-id> --visit  also one real visit through the
#                                               public URL (wakes it: ~6 min awake)
#
# A frequent public check would keep a scale-to-zero app awake all the time
# (~€48/month), so the frequent check asks OVH for the state, and only a daily
# --visit tests the whole path (gateway → wake-up → API → model server).
# Problems go to the desktop (notify-send) and every run to logs/aideploy-check.log.
# Prints only the state, never `ovhai app get` in full (it holds the app's key).
set -uo pipefail

APP=${1:?usage: aideploy-check.sh <app-id> [--visit]}
VISIT=${2:-}
LOG="$(cd "$(dirname "$0")/.." && pwd)/logs/aideploy-check.log"
OVHAI=${OVHAI:-$HOME/bin/ovhai}
mkdir -p "$(dirname "$LOG")"

log() { printf '%s %s\n' "$(date -Is)" "$*" >>"$LOG"; }
alert() {
    log "ALERT $*"
    notify-send -u critical "Terraria RAG on OVH" "$*" 2>/dev/null || true
}

info=$("$OVHAI" app get "$APP" -o json 2>/dev/null | jq -r '[.status.state // "?", .status.url // ""] | @tsv')
state=${info%%$'\t'*}
url=${info#*$'\t'}
case "$state" in
    RUNNING|SCALING|STANDBY|QUEUED|INITIALIZING) log "state $state" ;;
    "")  alert "couldn't read the app state (ovhai logged out?)"; exit 1 ;;
    *)   alert "app is $state (a STOPPED or FAILED app doesn't wake on visits)"; exit 1 ;;
esac

[ "$VISIT" = "--visit" ] || exit 0
[ -n "$url" ] || { alert "no app URL"; exit 1; }

# While it wakes, OVH's gateway answers 503 with a "booting" page: retry for up to 4 min.
start=$(date +%s)
while :; do
    body=$(curl -s -m 20 -w '\n%{http_code}' "$url/v1/health")
    code=${body##*$'\n'}
    elapsed=$(( $(date +%s) - start ))
    if [ "$code" = 200 ]; then
        model_ok=$(printf '%s' "${body%$'\n'*}" | jq -r '.model_server.ok' 2>/dev/null)
        if [ "$model_ok" = true ]; then
            log "visit ok in ${elapsed}s (was $state)"
            exit 0
        fi
        alert "site is up but the model server isn't reachable (key revoked or AI Endpoints down?)"
        exit 1
    fi
    if [ "$elapsed" -ge 240 ]; then
        alert "no answer from $url after ${elapsed}s (last HTTP $code)"
        exit 1
    fi
    sleep 10
done
