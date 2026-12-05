# Putting terraria-rag online on an OVH VPS

A step-by-step for one small VPS running `deploy/compose.prod.yaml`: Caddy
with HTTPS in front, the API (non-root, read-only), and the key proxy that
holds the OVH AI Endpoints key. Answers come from `qwen3.6-35b-a3b` on OVH
(DEVLOG §100–109). Commands marked **PC** run on your computer, the rest on
the server as the user `rag`.

Budget: VPS ~€7/month (re-check the price when buying) + ~$0.005 per answer;
the site caps answers at 500 a day (`RAG_DAILY_ANSWERS`), so at most ~$2.50/day.

## 0. In the OVHcloud Control Panel first

Menu paths as in OVHcloud's guides (December 2026); labels may move.

- [ ] **2FA on the account** (it controls the VPS console, reinstalls, DNS and
      billing): your name (top right) → *Access my account* → *Security* →
      *Enable two-factor authentication*. Use an authenticator app or a
      security key, add a second method, and keep the 10 backup codes in a
      password manager.
- [ ] **The project can use AI Endpoints:** Public Cloud → your project has a
      payment method (projects in Discovery mode can't call AI Endpoints).
- [ ] **A key just for the server:** Public Cloud → your project → *AI &
      Machine Learning* → *AI Endpoints* → *API keys* → *Create an API key*
      (name `terraria-rag-vps`, an expiry date if you want a rotation
      reminder). It is shown once: keep it for step 5, paste it nowhere else.
- [ ] **Spending alert:** Public Cloud → your project → *Cost center* →
      *Estimate of my next invoice* → *On-demand consumption alert* → *Create
      an alert* (e.g. $10). A warning on the forecast, not a hard stop: the
      site's daily cap is the hard limit.
- [ ] Optional, after step 1: **Edge Network Firewall** (Bare Metal Cloud →
      Network → IP → … next to the VPS IPv4): allow TCP 22, 80, 443 and
      established TCP, deny the rest last. It drops QUIC (UDP 443) whatever
      the rules say, so browsers use HTTP/2: fine. ufw (step 2) stays the
      main firewall.
- [ ] Optional, if the domain is at OVH (Web Cloud → Domain names): registrar
      lock, DNSSEC, and a CAA record allowing only `letsencrypt.org`.

## 1. Buy the VPS and a name

- [ ] OVH VPS **VPS-2** or bigger (4 vCore, 8 GB RAM; 4 GB is too tight for
      Chroma + BM25 + the embedding model). Image: **Debian 13** (or Ubuntu 24.04+).
      Region in the EU (Gravelines, Strasbourg, Roubaix).
- [ ] Add your SSH public key at order time (`cat ~/.ssh/id_ed25519.pub` on the PC;
      create one with `ssh-keygen -t ed25519` if there is none).
- [ ] A domain or subdomain you control, e.g. `rag.example.org`. In its DNS, an
      **A** record to the VPS's IPv4 (and **AAAA** to its IPv6 if it has one).
      Check from the PC: `dig +short rag.example.org` shows the VPS address.

## 2. First login and hardening (as root, once)

```sh
ssh debian@VPS_IP            # OVH's default user (ubuntu@ on Ubuntu)
sudo -i
apt update && apt full-upgrade -y
apt install -y podman git rsync ufw unattended-upgrades pipx
adduser --disabled-password --gecos "" rag
mkdir -p /home/rag/.ssh && cp ~debian/.ssh/authorized_keys /home/rag/.ssh/
chown -R rag:rag /home/rag/.ssh && chmod 700 /home/rag/.ssh
loginctl enable-linger rag   # rag's containers keep running after logout and start at boot
```

- [ ] SSH keys only: in `/etc/ssh/sshd_config` set `PasswordAuthentication no`
      and `PermitRootLogin no`, then `systemctl restart ssh`. **Before logging
      out**, check `ssh rag@VPS_IP` works from a second terminal.
- [ ] Firewall:
      ```sh
      ufw allow 22/tcp && ufw allow 80/tcp && ufw allow 443/tcp && ufw allow 443/udp
      ufw enable
      ```
      (Also allow only these in OVH's network firewall if you turn it on.)
- [ ] Security updates on their own: `dpkg-reconfigure -plow unattended-upgrades` (answer yes).
- [ ] Let rootless Podman's Caddy listen on 80 and 443:
      ```sh
      echo "net.ipv4.ip_unprivileged_port_start=80" > /etc/sysctl.d/80-rootless-ports.conf
      sysctl --system
      ```

## 3. Tools for the `rag` user

```sh
ssh rag@VPS_IP
pipx install podman-compose          # Debian's package is older than the 1.6 used here
pipx ensurepath && exec $SHELL -l
podman --version && podman-compose --version
systemctl --user enable --now podman-restart.service   # restarts containers after a reboot
```

## 4. Code and the index

```sh
git clone https://github.com/Nar67/terraria-rag.git && cd terraria-rag   # public repo: no key needed
mkdir -p data/index
```

**PC** (from the project folder; ~316 MB, includes the sprites):

```sh
rsync -az --info=progress2 data/index/ rag@VPS_IP:terraria-rag/data/index/
```

## 5. The OVH key and the domain (on the server, typed by you)

- [ ] The key as a Podman secret. Paste it, press Enter, then **Ctrl-D**; it is
      read from stdin, so it never lands in the shell history:
      ```sh
      podman secret create ovh_ai_key -
      podman secret ls                 # shows ovh_ai_key, never its value
      ```
      Use a key made for this server (OVH Control Panel → Public Cloud → AI
      Endpoints → API keys), so it can be revoked on its own.
- [ ] The domain, in `deploy/.env` (read by compose; never committed):
      ```sh
      echo "RAG_DOMAIN=rag.example.org" > deploy/.env
      ```

## 6. Build and start

```sh
podman compose -f deploy/compose.prod.yaml up -d --build    # first build ~5 min (web app + Python deps)
podman ps                                                   # api (healthy), key-proxy, caddy
```

Caddy fetches the Let's Encrypt certificate on the first request (DNS must
already point at the server, ports 80/443 open).

## 7. Check it

- [ ] `curl -s https://rag.example.org/v1/health` → `{"status":"ok", ...}`
- [ ] Open https://rag.example.org, ask a question, watch it stream, click 👍.
- [ ] `curl -sI http://rag.example.org/` → 308 to https.
- [ ] Logs and costs:
      ```sh
      podman run --rm -v terraria-rag_logs:/logs:z -v ./scripts:/s:ro,z \
        terraria-rag:latest python /s/logstats.py /logs
      ```
- [ ] Then tell Claude the domain: it checks TLS, headers, streaming, the limits
      and that the logs see real client addresses (as in DEVLOG §106).

## 8. Guard rails outside the server

- [ ] OVH Control Panel → Public Cloud project → **Billing / budget alert** for
      AI Endpoints (e.g. alert at $10/month).
- [ ] An uptime check on `https://rag.example.org/v1/health` (e.g. UptimeRobot
      or Better Stack, free tier), alerting by email.
- [ ] Note where things are: the index's source of truth is the PC's
      `data/index/`; certificates (`terraria-rag_caddy-data`) and logs
      (`terraria-rag_logs`) are volumes on the server. Nothing else needs a backup.

## Day-to-day

| Task | Command (on the server, in `~/terraria-rag`) |
|---|---|
| Update the code | `git pull && podman compose -f deploy/compose.prod.yaml up -d --build` |
| New index | PC: the `rsync` above; then `podman compose -f deploy/compose.prod.yaml restart api` (the API copies it in at start) |
| Status | `podman ps`; `podman logs --tail 50 terraria-rag_api_1` |
| Usage and cost | the `logstats.py` command in step 7 |
| Rotate the key | new key at OVH, then `podman secret rm ovh_ai_key && podman secret create ovh_ai_key -` and `podman compose -f deploy/compose.prod.yaml up -d --force-recreate key-proxy`; revoke the old key |
| Stop the site | `podman compose -f deploy/compose.prod.yaml down` (volumes stay) |
| Roll back | `git checkout <commit> && podman compose -f deploy/compose.prod.yaml up -d --build` |

## If something is wrong

- **No certificate / TLS error:** DNS not pointing at the server yet, or 80/443
  closed (ufw, OVH firewall, the sysctl in step 2). `podman logs terraria-rag_caddy_1`.
- **Health says the model server isn't ok:** the secret is missing or the key
  isn't allowed to call AI Endpoints (401 "not allowed on any tenant", DEVLOG
  §100); `podman logs terraria-rag_key-proxy_1`.
- **API not healthy:** `podman logs terraria-rag_api_1`; usually `data/index/`
  missing or incomplete (re-run the rsync).
- **Everyone gets "too many questions":** client addresses aren't reaching the
  API; Caddy must run on the host network (it does in compose.prod.yaml, §106).
