#!/usr/bin/env bash
# Resume the rl_co2 shootout: only run (method,seed) jobs whose curve CSV
# has not yet reached 100000 trips. Idempotent and safe to re-run.
set -u
cd "$(dirname "$0")/.."          # -> Simulation/
DIR=analysis/rl_co2
TARGET=100000

declare -a JOBS
for m in a b c d; do
  for s in 0 1 2 3 4; do
    f="$DIR/${m}_s${s}_curve.csv"
    trips=0
    if [ -f "$f" ]; then
      trips=$(tail -1 "$f" | cut -d, -f3)
      [ -z "$trips" ] && trips=0
    fi
    if [ "$trips" -lt "$TARGET" ]; then
      JOBS+=("$m $s")
    fi
  done
done

echo "[$(date +%H:%M:%S)] jobs to run: ${JOBS[*]:-<none>}"
if [ "${#JOBS[@]}" -eq 0 ]; then
  echo "All jobs complete."
  exit 0
fi

for j in "${JOBS[@]}"; do
  set -- $j
  m=$1; s=$2
  echo "[$(date +%H:%M:%S)] START $m seed $s"
  python3 -m rl_co2.run --method "$m" --seed "$s" --trips 100000 --eval-every 10000 --workers 1
  echo "[$(date +%H:%M:%S)] DONE $m seed $s"
done
echo "[$(date +%H:%M:%S)] ALL DONE"
