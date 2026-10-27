#!/bin/bash
# The kit campaign: runs every shard of a plan (sweeps/kit/make_plan.py) with chip_run, resumable (chip_run skips a shard
# whose file exists), and stops at the first shard whose summary is not exact (mismatch, markers, stamp anomalies, barrier
# errors) under a controlled schedule. Usage, from the repository root with the kit connected:
#   PY=~/qcfs-speck/Speck/.venv/bin/python bash sweeps/kit/run_plan.sh sweeps/kit/plan_C.txt results/exec/campaign
set -u
PLAN=${1:?plan file}; OUT=${2:-results/exec/campaign}; PY=${PY:-python}
LOG=$OUT/campaign.log; mkdir -p "$OUT"
while read -r exp L schedule start n extra; do
  [ -z "$exp" ] && continue
  tag="${schedule}"; t0=$(date +%s)
  stem=$(basename "$exp" .pt)
  if ls "$OUT"/chip_${stem}_${schedule}_T${L}_${start}-$((start+n))*.json 2>/dev/null | grep -qv "_log.json"; then
    echo "$(date +%F_%T) skip (exists) $exp T=$L $schedule $start+$n" | tee -a "$LOG"; continue
  fi
  if ! "$PY" Speck/run/chip_run.py "$exp" --T "$L" --schedule "$schedule" $extra --n "$n" --start "$start" --reset config --out-dir "$OUT" > "$OUT/last_shard.log" 2>&1; then
    echo "$(date +%F_%T) FAIL (exit) $exp T=$L $schedule $start+$n" | tee -a "$LOG"; tail -n 5 "$OUT/last_shard.log" | tee -a "$LOG"; exit 1
  fi
  f=$(ls -t "$OUT"/chip_${stem}_${schedule}_T${L}_${start}-$((start+n))*.json 2>/dev/null | grep -v "_log.json" | head -1)
  s=$("$PY" - "$f" "$schedule" <<'PYEOF'
import json, sys
d = json.load(open(sys.argv[1])); s = d["summary"]; sched = sys.argv[2]
ok = s["barrier_errors"] == 0 and s["markers_ok"] and s.get("stamp_anomalies", 0) == 0 and (sched == "native" or s["mismatch"] == 0)
print(("OK" if ok else "BAD"), "images", s["images"], "correct", s["correct"], "ref", s["reference_correct"], "mismatch", s["mismatch"], "anomalies", s.get("stamp_anomalies"), "s/img", s["seconds_per_image"])
PYEOF
)
  echo "$(date +%F_%T) $s | $exp T=$L $schedule $start+$n ($(( $(date +%s)-t0 )) s)" | tee -a "$LOG"
  case "$s" in BAD*) echo "stopping on an inexact shard: $f" | tee -a "$LOG"; exit 2;; esac
done < "$PLAN"
echo "$(date +%F_%T) PLAN COMPLETE $PLAN" | tee -a "$LOG"
