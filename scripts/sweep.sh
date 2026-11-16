#!/usr/bin/env bash
# Training sweep: by default 2 critics x 3 cache sizes x 3 seeds = 18 runs, then a results summary.
#
# Usage (from the repo root):
#   bash scripts/sweep.sh                                   # all 18 runs into runs/
#   bash scripts/sweep.sh --cache-sizes "1024" --out-dir /content/drive/MyDrive/pace/runs
#   bash scripts/sweep.sh --cache-sizes "64" --seeds "0" --total-decisions 16384 --out-dir runs_timing
#   bash scripts/sweep.sh --critics "mixed reverse"         # extra arms: privileged baseline only / bootstrap only
#
# Options:
#   --cache-sizes "64 256 1024"      --seeds "0 1 2"      --critics "standard privileged" (or "mixed reverse")
#   --out-dir runs                   --device auto        --config config.yaml
#   --total-decisions N              override the budget (e.g. a short timing run; use a separate --out-dir)
#
# Split the 18 runs across sessions by giving each a subset. Point --out-dir at persistent storage
# (Google Drive on Colab, /kaggle/working on Kaggle). A run that finishes writes {run}.done; rerunning
# the same command skips those, so a sweep cut off by a session timeout can be continued. A run that
# was cut off restarts from scratch (train.py cannot resume). Logs: {out-dir}/logs/{run}.log.
set -uo pipefail

CACHE_SIZES="64 256 1024"
SEEDS="0 1 2"
CRITICS="standard privileged"
OUT_DIR="runs"
DEVICE="auto"
CONFIG="config.yaml"
TOTAL=""
PYTHON="${PYTHON:-python}"

while [ $# -gt 0 ]; do
  case "$1" in
    --cache-sizes)     CACHE_SIZES="$2"; shift 2 ;;
    --seeds)           SEEDS="$2"; shift 2 ;;
    --critics)         CRITICS="$2"; shift 2 ;;
    --out-dir)         OUT_DIR="$2"; shift 2 ;;
    --device)          DEVICE="$2"; shift 2 ;;
    --config)          CONFIG="$2"; shift 2 ;;
    --total-decisions) TOTAL="$2"; shift 2 ;;
    -h|--help)         sed -n '2,20p' "$0"; exit 0 ;;
    *) echo "unknown option: $1 (see --help)" >&2; exit 2 ;;
  esac
done

mkdir -p "$OUT_DIR/logs"
failed=""
n_done=0; n_skipped=0; n_failed=0

for c in $CACHE_SIZES; do
  for critic in $CRITICS; do
    for seed in $SEEDS; do
      run="${critic}_c${c}_s${seed}"
      if [ -f "$OUT_DIR/$run.done" ]; then
        echo "skip $run (already finished)"
        n_skipped=$((n_skipped + 1))
        continue
      fi
      extra=""
      [ -n "$TOTAL" ] && extra="--total-decisions $TOTAL"
      echo "$(date '+%H:%M:%S') start $run  (log: $OUT_DIR/logs/$run.log)"
      # shellcheck disable=SC2086
      if "$PYTHON" -m scripts.train --critic "$critic" --cache-size "$c" --seed "$seed" --device "$DEVICE" \
           --config "$CONFIG" --out-dir "$OUT_DIR" $extra > "$OUT_DIR/logs/$run.log" 2>&1; then
        touch "$OUT_DIR/$run.done"
        echo "$(date '+%H:%M:%S') done  $run"
        n_done=$((n_done + 1))
      else
        echo "$(date '+%H:%M:%S') FAILED $run (last lines of the log below)" >&2
        tail -n 5 "$OUT_DIR/logs/$run.log" >&2
        failed="$failed $run"
        n_failed=$((n_failed + 1))
      fi
    done
  done
done

echo "finished: $n_done run, $n_skipped skipped, $n_failed failed"
echo "summary of every finished run in $OUT_DIR:"
"$PYTHON" -m scripts.evaluate --config "$CONFIG" summary --runs-dir "$OUT_DIR" || echo "summary failed" >&2

if [ -n "$failed" ]; then
  echo "failed runs:$failed" >&2
  exit 1
fi
