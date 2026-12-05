# Deploying on OVH AI Deploy with scale to zero (DEVLOG §110, §111)

The site runs as an AI Deploy app that sleeps when nobody visits and wakes up
on the next visit. Measured (§110): it goes to sleep (STANDBY) 5 min 50 s after
the last visit; waking up takes 55–85 s, and meanwhile visitors see OVH's
"Service Booting Up" page, which reloads every 10 s (API clients get a 503 and
must retry). Warm answers take 8–19 s. You pay €0.066/h for 2 vCPU only while
it is awake, at least ~6 min per wake-up.

What counts as a visit: only requests through the public gateway. OVH's
readiness probe (`/v1/health` every 10 s) and its `/metrics` scraper don't keep
the app awake. Client IPs arrive in X-Forwarded-For, so the per-IP limits work.

The app's own start takes ~2 s locally; almost all the wake-up is OVH
scheduling the container and pulling the 2 GB image.

## 1. Build and push the image (PC, you)

Shortcut once the app exists: `scripts/aideploy-push.sh` runs this step and
step 6, then visits the site and checks that the new image is the one running.

The image holds code and the wiki index (CC BY-NC-SA), no secrets. It lives in
a **private** GHCR package. Pushing needs a GitHub token with `write:packages`
(`podman login` asks for it without echoing).

```sh
podman build -t terraria-rag:latest .
uv run python scripts/slim_index.py data/index data/aideploy-index   # without Chroma's unused full-text tables
podman build -f deploy/aideploy/Dockerfile -t terraria-rag-aideploy:latest data/aideploy-index
podman login ghcr.io -u Nar67
podman tag terraria-rag-aideploy:latest ghcr.io/nar67/terraria-rag-aideploy:latest
podman push ghcr.io/nar67/terraria-rag-aideploy:latest
```

## 2. Let OVH pull the private image (once, you)

AI Deploy can't pull a private package until it has a registry login. Without
one the app fails with `ImagePullBackOff`. The panel's Configuration → Docker
registries page only lists the shared registry, so add it with the CLI and a
separate GitHub token that has only `read:packages` (note its expiry date):

```sh
ovhai registry add ghcr.io -u Nar67 --password-from-stdin
```

## 3. Create the app (OVHcloud Control Panel, you)

Public Cloud → your project → **AI & Machine Learning** → **AI Deploy** →
**Deploy an app**:

- Region: **GRA** (next to AI Endpoints).
- Image: `ghcr.io/nar67/terraria-rag-aideploy:latest`
- Resources: **CPU**, 2 × ai1-1-cpu (the app uses ~0.7 GB RAM).
- HTTP port: **8080**.
- Privacy: **Public** (no token for visitors).
- Auto-scaling: **enabled**, minimum replicas **0**, maximum **1**, metric CPU,
  threshold 75 %, scale down after **60 s**, scale to 0 after **300 s**.

The create form has no field for environment variables, and labels are not
environment variables. Add the AI Endpoints key afterwards with the CLI. Use a
key made for this app, so you can revoke it on its own:

```sh
ovhai app update <app-id> -e RAG_LLM_KEY=<key>
```

## 4. Check it (anyone, no key needed)

- Visit `https://<app-id>.app.gra.ai.cloud.ovh.net/`. If the app is asleep, the
  booting page shows first and the site appears within ~1–1.5 min.
- Read the state without printing the configuration (it holds the key):
  `ovhai app get <app-id> -o json | jq '.status.state'`.
  RUNNING / SCALING = awake (billed), STANDBY = asleep (not billed).
- Things that are easy to get wrong:
  - A **STOPPED** app does not wake up on a visit; it stays down and answers 503.
  - With minimum replicas 0, `ovhai app start` goes straight to STANDBY. The
    first visit wakes it.

## 5. Monitoring and spending alert

**Uptime check.** Don't point an external uptime monitor at the public URL.
Every check through the gateway counts as a visit, so a check every 5 min keeps
the app awake permanently (~€48/month instead of ≪ €1). Instead,
`scripts/aideploy-check.sh <app-id>` asks OVH for the state, which never wakes
the app, and alerts (notify-send + `logs/aideploy-check.log`) when the app is
STOPPED or FAILED or the state can't be read. With `--visit` it also makes one
real visit, waits through the wake-up (up to 4 min), and checks that the model
server is reachable. It runs from two systemd user timers on the PC:

```sh
systemctl --user list-timers | grep aideploy   # terraria-aideploy-check (15 min), -visit (daily 10:00)
journalctl --user -u terraria-aideploy-visit   # or: cat logs/aideploy-check.log
```

The daily visit costs one wake-up, about 6 min awake (~€0.2/month). The check
runs only while the PC is on, and the visit timer catches up after boot
(Persistent=true).

**Spending alert (panel, you).** Public Cloud → your project → **Billing
control** (Project management) → **Alerts** / "Configure an alert" → set a
monthly threshold (e.g. €5) and an email address. The app should cost ≪ €1 a
month, so an alert means it is staying awake (a stuck visitor, a crawler, or a
monitor hitting the public URL). AI Endpoints usage is billed on the same
project, so the alert covers token spend too.

## 6. Update to a new image

Push the image again (step 1), then restart the app so it pulls the image:
`ovhai app stop <app-id>`, then `ovhai app start <app-id>`. It returns to
STANDBY, and the next visit should run the new image. This hasn't been tested
yet. To check, call `GET /metrics` from inside the container or look for a
change you can see on the site. If it still runs the old image, push with a new
tag and point the app at that tag.

## 7. Take it down

Stop and delete the app (`ovhai app delete <app-id>` or the panel; a stopped
app costs nothing but storage), revoke its AI Endpoints key and the
`read:packages` token. Turn off the checks:
`systemctl --user disable --now terraria-aideploy-check.timer terraria-aideploy-visit.timer`.
