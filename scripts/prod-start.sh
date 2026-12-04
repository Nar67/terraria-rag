#!/bin/sh
# Start the API in production (compose.prod.yaml, DEVLOG §106).
#
# Chroma can't open a read-only index (§93), and a bind-mounted ./index on the
# host isn't writable by the container's user. So, as root: copy the index
# from /seed (read-only) into /app/data/index (a volume), give it to the app user;
# then drop to that user for good and start uvicorn. Doing the copy here
# rather than in a separate service avoids a race (§106: the API opened the
# index while the copy was still running).
set -eu
APP_UID=10001

find /app/data/index -mindepth 1 -delete
cp -a /seed/. /app/data/index/
chown -R "$APP_UID:$APP_UID" /app/data/index
# the structured logs (obs.py): a volume the app user writes, kept across restarts
mkdir -p /app/logs && chown "$APP_UID:$APP_UID" /app/logs

# Behind Caddy on the compose network (nothing else can reach port 8000):
# trust its X-Forwarded-For so the per-IP limits see the real client.
exec setpriv --reuid="$APP_UID" --regid="$APP_UID" --clear-groups --inh-caps=-all --bounding-set=-all \
    uvicorn terraria_rag.api:app --host 0.0.0.0 --port 8000 --proxy-headers --forwarded-allow-ips '*'
