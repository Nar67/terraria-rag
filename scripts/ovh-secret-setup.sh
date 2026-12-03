#!/bin/sh
# Create the Podman secret `ovh_ai_key` on this PC, backed by KWallet
# (DEVLOG F.27). Run it yourself, once, after storing the key with:
#   secret-tool store --label='OVH AI Endpoints' service ovh-ai-endpoints
# On the VPS use the default driver instead: podman secret create ovh_ai_key -
set -eu
driver="$(cd "$(dirname "$0")" && pwd)/ovh-secret-driver.sh"
chmod +x "$driver"

if ! secret-tool lookup service ovh-ai-endpoints >/dev/null 2>&1; then
  echo "No key in KWallet yet: run secret-tool store --label='OVH AI Endpoints' service ovh-ai-endpoints" >&2
  exit 1
fi

podman secret rm ovh_ai_key >/dev/null 2>&1 || true
# The data on stdin is a placeholder: the driver's store discards it.
printf 'in-kwallet' | podman secret create --driver shell \
  --driver-opts "list=$driver list,lookup=$driver lookup,store=$driver store,delete=$driver delete" \
  ovh_ai_key -
podman secret ls --filter name=ovh_ai_key
