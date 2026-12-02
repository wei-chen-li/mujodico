#!/bin/bash
# step 2: backbone polish (honest law) from the automated pipeline's best controls per seed
P=/storage/ice1/5/3/gchou3/mujodico-dev/mujodico_transfer_2026-11-24/mujodico-main-dev/mujodico/docs/handoff_2026-12-01_pop
F=/storage/ice1/5/3/gchou3/mujodico-dev/mujodico_transfer_2026-11-24/mujodico-main-dev/mujodico/docs/handoff_2026-11-30_speed/scripts
PEN=$1; CUBE=$2
env TASK=AllegroPenBoardLift20H MEMFRAC=0.4 ITER_CAP=2000 JAX_PLATFORMS= TGATE=0.5 TGATE_SCOPE=true TRUE_STEP=sap \
  FROM_US=$P/results/auto/${PEN}_AllegroPenBoardLift20_{seed}.npz \
  bash $F/fast.sh quick $(seq -s, 0 7) P2${PEN} $P/scripts/geo/tool_fast_geo.sh FEFF=1 RESDIR=$P/results/auto/pol > $P/logs/auto/pol_${PEN}.log 2>&1 &
bash $P/scripts/geo/pol_geo.sh $(seq -s, 40 47) P2${CUBE} GripperCubeLift --from-us $P/results/auto/${CUBE}_GripperCubeLift_{seed}.npz > $P/logs/auto/pol_${CUBE}.log 2>&1 &
wait
echo "POLISH_DONE $PEN $CUBE" >> $P/logs/geo/prior_swap_times.log
