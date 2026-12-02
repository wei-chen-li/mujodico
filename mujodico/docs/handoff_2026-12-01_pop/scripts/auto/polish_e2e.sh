#!/bin/bash
# backbone polish (honest) from the automated pipeline's best controls. usage: polish_e2e.sh LABEL HELD_TASK BASE_TASK SEEDS(csv) KIND(tool|grip)
P=/storage/ice1/5/3/gchou3/mujodico-dev/mujodico_transfer_2026-11-24/mujodico-main-dev/mujodico/docs/handoff_2026-12-01_pop
F=/storage/ice1/5/3/gchou3/mujodico-dev/mujodico_transfer_2026-11-24/mujodico-main-dev/mujodico/docs/handoff_2026-11-30_speed/scripts
L=$1; HT=$2; BT=$3; S=$4; KIND=$5
if [ "$KIND" = tool ]; then
  env TASK=$HT MEMFRAC=0.3 ITER_CAP=2000 JAX_PLATFORMS= TGATE=0.5 TGATE_SCOPE=true TRUE_STEP=sap FROM_US=$P/results/auto/${L}_${BT}_{seed}.npz \
    bash $F/fast.sh quick $S P2$L $P/scripts/geo/tool_fast_geo.sh FEFF=1 RESDIR=$P/results/auto/pol > $P/logs/auto/bench/polish_${L}_${BT}.log 2>&1
else
  bash $P/scripts/geo/pol_geo.sh $S P2$L $BT --from-us $P/results/auto/${L}_${BT}_{seed}.npz > $P/logs/auto/bench/polish_${L}_${BT}.log 2>&1
fi
echo "POLISH_DONE $L $BT" >> $P/logs/auto/bench/done.log
