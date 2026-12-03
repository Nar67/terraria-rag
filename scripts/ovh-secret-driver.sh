#!/bin/sh
# Podman "shell" secret driver for the OVH key (DEVLOG F.27): the key stays
# in KWallet and is looked up only when a container that uses the secret
# starts. Installed by scripts/ovh-secret-setup.sh; the user runs that, not
# Claude.
#
#   lookup  print the key (Podman mounts it at /run/secrets/ovh_ai_key)
#   store   Podman hands over the secret's data at create time: discarded,
#           since the key is already in KWallet; remember the secret's id
#   list    the ids this driver knows
#   delete  forget the id (the key stays in KWallet: secret-tool clear ...)
set -eu
state="${XDG_CONFIG_HOME:-$HOME/.config}/terraria-rag/ovh-secret-id"

case "${1:-}" in
  lookup) exec secret-tool lookup service ovh-ai-endpoints ;;
  store)  cat >/dev/null; mkdir -p "$(dirname "$state")"; printf '%s\n' "$SECRET_ID" > "$state" ;;
  list)   [ -f "$state" ] && cat "$state" || true ;;
  delete) rm -f "$state" ;;
  *)      echo "usage: $0 lookup|store|list|delete" >&2; exit 2 ;;
esac
