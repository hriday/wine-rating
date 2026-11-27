# Label-reading backend (wine.moosha.org/api)

The site's label scanner sends a reduced JPEG (max 1,800 px) here; `label_api.py` asks Claude
(`claude-opus-5-5`, low effort, structured JSON output) to read it and returns producer, place,
vintage and the best-matching chart. The API key stays on the server.

| What | Where (on desal) |
|---|---|
| Code + venv | `/opt/wine-label/` (`label_api.py`, `requirements.txt`, `venv/`) |
| Secrets | `/etc/wine-label/env` (root:winelabel, 640): `ANTHROPIC_API_KEY`, `WINE_ACCESS_CODE_HASH`, `WINE_COOKIE_SECRET` |
| Service | `wine-label.service` (user `winelabel`, 127.0.0.1:8090, read-only filesystem) |
| Routing | `/etc/caddy/sites/wine.caddy` (copy in this folder): `/api/*` -> 8090 |

**Limits** (env vars, defaults): `WINE_ANON_PER_MIN=2` per visitor IP, `WINE_OWNER_PER_MIN=20`
when signed in with the owner access code, `WINE_DAILY_CAP=300` reads a day in total.
Photos are never written to disk or logged; logs hold only token counts.

**Set or change the key / access code** (prompts without echoing):
`ssh -t root@desal.moosha.org /opt/wine-label/set-secrets.sh`

**Update the code:**
`rsync -az server/label_api.py root@desal.moosha.org:/opt/wine-label/ && ssh root@desal.moosha.org systemctl restart wine-label`

**Logs:** `ssh root@desal.moosha.org journalctl -u wine-label -f`

## Host hardening on desal (2026-11-26)

- SSH is key-only: `/etc/ssh/sshd_config.d/01-hardening.conf` (no passwords, root by key only).
  Locked out? Use DigitalOcean's web console (Droplet → Access → Launch Droplet Console).
- fail2ban bans an IP after 5 failed SSH logins in 10 min (1 h, doubling for repeat offenders up
  to a week): `/etc/fail2ban/jail.local`. Ubuntu 24.04 logs SSH under `ssh.service`, so the jail
  sets `journalmatch` explicitly.
  Status: `fail2ban-client status sshd`   Unban: `fail2ban-client set sshd unbanip <ip>`

## Several photos and the website lookup (2026-11-26)

- `/api/read-label` takes either one raw JPEG (older pages) or JSON `{"images": [base64 JPEG ×1–3], "prior": {...}}`:
  front + back of one bottle in one read, or a follow-up photo plus the text of the earlier reading.
  One request counts as one scan for the rate limits. Caddy's body limit is 12 MB for this.
- If the region or year is still missing and the label prints a website, Claude reads up to 3 pages
  of that one domain (Anthropic's `web_fetch` tool, `allowed_domains` = that site; our server fetches
  nothing). ~24k input tokens, about 10¢. Capped by `WINE_WEB_DAILY_CAP` (default 30 a day).
  The result comes back as `"web"` and the page labels it as coming from the winery's site.
