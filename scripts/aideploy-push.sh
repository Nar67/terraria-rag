#!/usr/bin/env bash
# Build, push and roll out a new image to the OVH AI Deploy app
# (deploy/aideploy/STEPS.md §1 and §6, DEVLOG §112).
#
#   scripts/aideploy-push.sh [app-id]
#
# 1. builds the web app, the main image, a slimmed copy of the index
#    (scripts/slim_index.py) and the AI Deploy image with it inside
# 2. pushes it to GHCR (asks for the write:packages token if not logged in)
# 3. restarts the app so it pulls the new image (stop → STOPPED → start)
# 4. visits the site, waits through the wake-up, and checks that the new
#    image is live (privacy note in the page), /metrics stays hidden and
#    /mcp answers
#
# Run it yourself: Claude's session can't run rootless Podman.
# Never prints `ovhai app get` in full (the config holds the app's key).
set -euo pipefail

APP=${1:-7fcd9f58-f0c2-4091-af8e-34f109e6e0b7}
IMAGE=ghcr.io/nar67/terraria-rag-aideploy:latest
OVHAI=${OVHAI:-$HOME/bin/ovhai}
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"

step() { printf '\n\033[1m== %s\033[0m\n' "$*"; }
state() { "$OVHAI" app get "$APP" -o json | jq -r '.status.state'; }
wait_state() {  # wait_state STATE... (up to 5 min)
    local s t0=$SECONDS
    while :; do
        s=$(state)
        for want in "$@"; do [ "$s" = "$want" ] && { echo "  state $s"; return 0; }; done
        [ $((SECONDS - t0)) -ge 300 ] && { echo "  still $s after 5 min" >&2; return 1; }
        sleep 5
    done
}

[ -d data/index ] || { echo "data/index missing" >&2; exit 1; }
git diff --quiet HEAD -- terraria_rag web/src || echo "note: uncommitted changes in terraria_rag/ or web/src go into the image"

step "1/4 build"
(cd web && npm run build)
podman build -t terraria-rag:latest .
uv run python scripts/slim_index.py data/index data/aideploy-index
podman build -f deploy/aideploy/Dockerfile -t terraria-rag-aideploy:latest data/aideploy-index
echo "  image size: $(podman image inspect terraria-rag-aideploy:latest --format '{{.Size}}' | numfmt --to=si)B"

step "2/4 push"
podman login --get-login ghcr.io >/dev/null 2>&1 || podman login ghcr.io -u Nar67
podman tag terraria-rag-aideploy:latest "$IMAGE"
podman push "$IMAGE"

step "3/4 restart the app ($APP)"
echo "  was $(state)"
"$OVHAI" app stop "$APP" >/dev/null
wait_state STOPPED
"$OVHAI" app start "$APP" >/dev/null
wait_state STANDBY RUNNING

step "4/4 visit and check"
URL=$("$OVHAI" app get "$APP" -o json | jq -r '.status.url')
t0=$SECONDS
until [ "$(curl -s -o /dev/null -m 20 -w '%{http_code}' "$URL/v1/health")" = 200 ]; do
    [ $((SECONDS - t0)) -ge 300 ] && { echo "  no answer after 5 min" >&2; exit 1; }
    sleep 5
done
echo "  up in $((SECONDS - t0)) s"

js=$(curl -s "$URL/" | grep -o '/assets/[^"]*\.js' | head -1)
if curl -s "$URL$js" | grep -q 'This site doesn'; then
    echo "  new image live: privacy note found"
else
    echo "  OLD image still running (no privacy note): stop/start didn't pull :latest" >&2
    exit 1
fi
code=$(curl -s -o /dev/null -w '%{http_code}' "$URL/metrics")
[ "$code" = 404 ] && echo "  /metrics hidden from the public (404)" || echo "  WARNING: /metrics answered $code publicly" >&2
echo "  model server ok: $(curl -s "$URL/v1/health" | jq -r '.model_server.ok')"
mcp=$(curl -s -o /dev/null -w '%{http_code}' "$URL/mcp" -H 'content-type: application/json' \
    -H 'accept: application/json, text/event-stream' -d '{"jsonrpc":"2.0","id":1,"method":"tools/list"}')
[ "$mcp" = 200 ] && echo "  /mcp answers (tools/list 200)" || echo "  WARNING: /mcp answered $mcp" >&2
echo "Done. It falls asleep ~6 min after the last visit."
