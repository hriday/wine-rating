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
