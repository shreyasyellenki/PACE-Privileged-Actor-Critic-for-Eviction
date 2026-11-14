#!/usr/bin/env bash
# 2 critics x 3 cache sizes x 3 seeds = 18 runs
set -euo pipefail
for c in 64 256 1024; do
  for critic in standard privileged; do
    for seed in 0 1 2; do
      python -m scripts.train --critic $critic --cache-size $c --seed $seed
    done
  done
done
