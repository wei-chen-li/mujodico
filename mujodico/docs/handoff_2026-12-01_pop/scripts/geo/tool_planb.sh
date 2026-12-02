#!/bin/bash
# Allegro tool-lift (phase 1 of the long-horizon tasks): LP prior -> markov rounding in pinch_allegro_tool -> xfer_tool (track 3, arrival 4, ILC 2, top 4), honest
# usage: tool_planb.sh TASK KWTAG LABEL [pop_round args]
P=/storage/ice1/5/3/gchou3/mujodico-dev/mujodico_transfer_2026-11-24/mujodico-main-dev/mujodico/docs/handoff_2026-12-01_pop; cd $P
TASK=$1; KT=$2; TAG=$3; shift 3
PY=/storage/ice1/5/3/gchou3/tap_sos_jax_paper/.venv/bin/python; export JAX_PLATFORMS=cpu OMP_NUM_THREADS=1; t0=$(date +%s)
KW="{\"dmax\": 0.03, \"seedmap\": \"$P/results/geo/kw_$KT.json\"}"
[ -e results/geo/${KT}lp_s19_round.npz ] || $PY scripts/geo/wrench_lp.py --model pinch_allegro_tool --N 15 --seeds 0-19 --kw "$KW" --lp sa1 --mix 0.2 --out results/geo/${KT}lp > logs/geo/${KT}lp.log 2>&1
for s in $(seq 0 19); do
  while [ $(jobs -r | wc -l) -ge ${PAR:-3} ]; do sleep 2; done
  $PY scripts/geo/round_geo.py --model pinch_allegro_tool --N 15 --seed $s --traj results/geo/${KT}lp_s${s}_round.npz --workers 4 --K 32 --top 8 --sampler markov \
     --kw "$KW" "$@" --out results/geo/rnd_${TAG}_s$s.json > results/geo/rnd_${TAG}_s$s.log 2>&1 &
done; wait
echo "ROUND_DONE $TAG $(( $(date +%s)-t0 )) s" >> logs/geo/prior_swap_times.log
cd /storage/ice1/5/3/gchou3/mujodico-dev/mujodico_transfer_2026-11-24/mujodico-main-dev; source pace_env.sh >/dev/null 2>&1; export JAX_PLATFORMS=cpu
for r in 0 1 2 3; do ch=$(seq -s, $r 4 19)
  .venv/bin/python $P/scripts/geo/xfer_tool.py --task $TASK --plans "$P/results/geo/rnd_${TAG}_s{seed}_plans.npz" --seeds $ch --law honest \
     --label $TAG --top 4 --track 3 --arrival 4 --ilc 2 --out $P/results/geo/p0_tool.jsonl > $P/logs/geo/xt_${TAG}_$r.log 2>&1 &
done; wait
echo "P0_DONE $TAG" >> $P/logs/geo/prior_swap_times.log
