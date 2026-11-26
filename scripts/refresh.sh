#!/bin/sh
# Weekly refresh: new weather + fire data -> features -> forecasts -> site -> wine.moosha.org.
#
# What it re-runs, and what it doesn't:
#   yes  weather (last few weeks only), fires, ClickHouse load + features, the forecasts for
#        unscored vintages (04c: TabICL, ~1 min), envelope, site export, deploy
#   no   the full model comparison and backtests (04_models, 04d-04g): they only change when
#        the critics' scores change. Re-run those by hand after adding scores to data/ratings.csv.
#
# Run by launchd every Monday morning (see scripts/org.moosha.wine-refresh.plist); also safe
# to run by hand:  sh scripts/refresh.sh      Log: logs/refresh.log
# Nothing is deployed unless every step succeeds and the new data.json passes sanity checks.
set -eu
cd "$(dirname "$0")/.."
mkdir -p logs
LOG=logs/refresh.log
exec >>"$LOG" 2>&1
PY=.venv/bin/python
export PATH="/usr/bin:/bin:/usr/sbin:/sbin:/opt/homebrew/bin:$PATH"

echo "=== refresh $(date '+%Y-%m-%d %H:%M:%S') ==="
# One run at a time.
if ! mkdir logs/refresh.lock 2>/dev/null; then echo "another refresh is running; exiting"; exit 0; fi
STARTED_CH=""
cleanup() {
  [ -n "$STARTED_CH" ] && kill "$STARTED_CH" 2>/dev/null && echo "stopped ClickHouse"
  rmdir logs/refresh.lock 2>/dev/null || true
}
trap cleanup EXIT
step() { echo "--- $(date '+%H:%M:%S') $*"; }

# ClickHouse: use it if it's already running, otherwise start it just for this run.
if ! curl -s --max-time 2 http://localhost:8123/ping >/dev/null; then
  step "starting ClickHouse"
  (cd db && exec ../bin/clickhouse server >server.log 2>&1) &
  STARTED_CH=$!
  for _ in $(seq 1 30); do curl -s --max-time 2 http://localhost:8123/ping >/dev/null && break; sleep 1; done
fi

step "weather";      $PY scripts/01_fetch_weather.py --update
step "fires";        $PY scripts/01b_fetch_fires.py || echo "WARNING: fire update failed; keeping last fire data"
step "load";         $PY scripts/02_load.py
step "features";     $PY scripts/03_build_features.py
step "forecasts";    $PY scripts/04c_predict_recent.py
step "envelope";     $PY scripts/05b_envelope.py
step "export";       $PY scripts/06_export_site.py

step "sanity checks"
$PY - <<'EOF'
import json, subprocess, sys
d = json.load(open("site/data.json"))
prev = json.loads(subprocess.run(["git", "show", "HEAD:site/data.json"], capture_output=True, text=True).stdout or "{}")
problems = []
if len(d["regions"]) < 56: problems.append(f"only {len(d['regions'])} regions")
if sum(len(v) for v in d["history"].values()) < 1000: problems.append("history shrank")
if prev and d["weather_through"] < prev.get("weather_through", ""): problems.append("weather went backwards")
if not d.get("envelope"): problems.append("no envelope")
if problems:
    sys.exit("NOT deploying: " + "; ".join(problems))
print(f"ok: weather through {d['weather_through']}, {len(d['regions'])} regions")
EOF

step "deploy";       sh scripts/deploy_site.sh

step "commit"
# Only these generated files: anything else you have staged is left alone.
FILES="site/data.json outputs/results/features_all.csv outputs/results/modelling_table.csv
  $(ls outputs/results/forecast_*.csv outputs/results/envelope_*) outputs/charts/08_envelope.png outputs/charts/09_variety_fit.png"
git add -- $FILES
if git diff --cached --quiet -- $FILES; then echo "no changes to commit"
else git commit -q -m "Weekly data refresh: weather through $($PY -c 'import json;print(json.load(open("site/data.json"))["weather_through"])')" -- $FILES && echo "committed"; fi
echo "=== done $(date '+%H:%M:%S') ==="
