#!/bin/bash
# cmp_stages.py driver: priors s41-47, then arms ORACLE / F1 / BASE on s40-47 (4 seeds at a time)
cd /storage/ice1/5/3/gchou3/mujodico-dev/mujodico_transfer_2026-11-24/mujodico-main-dev; source pace_env.sh >/dev/null 2>&1
export JAX_PLATFORMS=cpu OMP_NUM_THREADS=1 PYTHONUNBUFFERED=1 AUTO_ALIGN=0
P=mujodico/docs/handoff_2026-12-01_pop; LG=$P/logs/auto/cmp; mkdir -p $LG
for s in 41 42 43 44 45 46 47; do .venv/bin/python $P/scripts/auto/cmp_stages.py prior $s > $LG/prior_$s.log 2>&1; done
for arm in ORACLE F1 BASE; do
  for grp in "40 41 42 43" "44 45 46 47"; do
    for s in $grp; do .venv/bin/python $P/scripts/auto/cmp_stages.py run $arm $s > $LG/${arm}_$s.log 2>&1 & done; wait
  done
done
echo ALLDONE
