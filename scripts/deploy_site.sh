#!/bin/sh
# Copy the static site to wine.moosha.org (DigitalOcean droplet "desal", served by Caddy).
# Caddy config lives on the server at /etc/caddy/sites/wine.caddy (copy in server/); this only
# syncs files, so re-running it is safe. Run from the project root:  sh scripts/deploy_site.sh
# Retries: bots hammering desal's SSH port can make sshd drop a new connection now and then.
set -e
cd "$(dirname "$0")/.."   # paths below are relative to the project root
try() { for n in 1 2 3 4 5; do "$@" && return 0; echo "  attempt $n failed; retrying in $((n * 20))s"; sleep $((n * 20)); done; return 1; }
try rsync -az --delete --exclude '.DS_Store' -e "ssh -o BatchMode=yes -o ConnectTimeout=20" site/ root@desal.moosha.org:/var/www/wine/
try ssh -o BatchMode=yes -o ConnectTimeout=20 root@desal.moosha.org 'chmod -R a+rX /var/www/wine'
# Owner-only training data: outside the public web folder, readable by the label backend only.
if [ -f private/training.json ]; then
  try ssh -o BatchMode=yes -o ConnectTimeout=20 root@desal.moosha.org 'install -d -o root -g winelabel -m 750 /var/lib/wine-label'
  try rsync -az -e "ssh -o BatchMode=yes -o ConnectTimeout=20" private/training.json root@desal.moosha.org:/var/lib/wine-label/training.json
  try ssh -o BatchMode=yes -o ConnectTimeout=20 root@desal.moosha.org 'chown root:winelabel /var/lib/wine-label/training.json && chmod 640 /var/lib/wine-label/training.json'
fi
curl -s -o /dev/null -w "https://wine.moosha.org/ -> %{http_code}\n" https://wine.moosha.org/
