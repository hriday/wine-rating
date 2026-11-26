#!/bin/sh
# Run on the server as root:  /opt/wine-label/set-secrets.sh
# Asks for the Anthropic API key and an owner access code WITHOUT echoing them, writes
# /etc/wine-label/env (root:winelabel, mode 640), and restarts the service.
# Leave an answer empty to keep the current value.
set -e
if [ ! -t 0 ]; then
  echo "This script needs a real terminal to ask for the key without showing it."
  echo "Run it from a Terminal window:  ssh -t root@desal.moosha.org /opt/wine-label/set-secrets.sh"
  exit 1
fi
ENV=/etc/wine-label/env
touch "$ENV"; chown root:winelabel "$ENV"; chmod 640 "$ENV"
get() { grep "^$1=" "$ENV" | head -1 | cut -d= -f2-; }
put() { tmp=$(mktemp); grep -v "^$1=" "$ENV" > "$tmp" || true; echo "$1=$2" >> "$tmp"; cat "$tmp" > "$ENV"; rm -f "$tmp"; }

[ -n "$(get WINE_COOKIE_SECRET)" ] || put WINE_COOKIE_SECRET "$(openssl rand -hex 32)"

stty -echo; printf "Anthropic API key (sk-ant-...): "; read KEY; stty echo; echo
[ -n "$KEY" ] && put ANTHROPIC_API_KEY "$KEY"

stty -echo; printf "Owner access code (a long passphrase): "; read CODE; stty echo; echo
if [ -n "$CODE" ]; then
  SALT=$(openssl rand -hex 16)
  HASH=$(CODE="$CODE" SALT="$SALT" python3 -c 'import hashlib,os;print(hashlib.scrypt(os.environ["CODE"].encode(),salt=bytes.fromhex(os.environ["SALT"]),n=2**14,r=8,p=1).hex())')
  put WINE_ACCESS_CODE_HASH "scrypt\$$SALT\$$HASH"
  # Changing the code also signs out every existing session.
  put WINE_COOKIE_SECRET "$(openssl rand -hex 32)"
fi
unset KEY CODE
systemctl restart wine-label
echo "Saved. Status: $(curl -s http://127.0.0.1:8090/api/status)"
