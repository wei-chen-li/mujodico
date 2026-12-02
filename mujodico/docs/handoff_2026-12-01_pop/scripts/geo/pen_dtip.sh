#!/bin/bash
# pen tool-lift: per-actuator-group speed bound (dtip: fingertip motion relative to the wrist per abstract step), seeds 0-3
P=/storage/ice1/5/3/gchou3/mujodico-dev/mujodico_transfer_2026-11-24/mujodico-main-dev/mujodico/docs/handoff_2026-12-01_pop; cd $P
PY=/storage/ice1/5/3/gchou3/tap_sos_jax_paper/.venv/bin/python; export JAX_PLATFORMS=cpu OMP_NUM_THREADS=1
for DT in 0.01 0.005; do TAG=PEND${DT#0.}
  KW="{\"dmax\": 0.03, \"dtip\": $DT, \"seedmap\": \"$P/results/geo/kw_pen.json\"}"
  $PY scripts/geo/wrench_lp.py --model pinch_allegro_tool --N 15 --seeds 0-3 --kw "$KW" --lp sa1 --mix 0.2 --out results/geo/${TAG}lp > logs/geo/${TAG}lp.log 2>&1
  for s in 0 1 2 3; do $PY scripts/geo/round_geo.py --model pinch_allegro_tool --N 15 --seed $s --traj results/geo/${TAG}lp_s${s}_round.npz --workers 3 --K 32 --top 8 --sampler markov \
     --kw "$KW" --out results/geo/rnd_${TAG}_s$s.json > results/geo/rnd_${TAG}_s$s.log 2>&1 & done; wait
  cd /storage/ice1/5/3/gchou3/mujodico-dev/mujodico_transfer_2026-11-24/mujodico-main-dev; source pace_env.sh >/dev/null 2>&1
  for s in 0 1 2 3; do .venv/bin/python $P/scripts/geo/xfer_tool.py --task AllegroPenBoardLift --plans "$P/results/geo/rnd_${TAG}_s{seed}_plans.npz" --seeds $s --law honest \
     --label $TAG --top 4 --track 3 --arrival 4 --ilc 2 --out $P/results/geo/p0_tool.jsonl > $P/logs/geo/xt_${TAG}_$s.log 2>&1 & done; wait
  cd $P
done
echo "P0_DONE PEN_dtip" >> logs/geo/prior_swap_times.log
