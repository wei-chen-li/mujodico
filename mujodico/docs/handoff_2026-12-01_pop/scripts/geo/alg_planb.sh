#!/bin/bash
# E8.2 Allegro bar (AllegroBBarLift20H): LP prior (or uniform) -> markov rounding in pinch_allegro -> xfer_allegro (track 3 + ILC 2, top 4), honest
P=/storage/ice1/5/3/gchou3/mujodico-dev/mujodico_transfer_2026-11-24/mujodico-main-dev/mujodico/docs/handoff_2026-12-01_pop; cd $P
while pgrep -f "[k]s_sweep.sh" >/dev/null; do sleep 20; done
TAG=$1; shift
PY=/storage/ice1/5/3/gchou3/tap_sos_jax_paper/.venv/bin/python; export JAX_PLATFORMS=cpu OMP_NUM_THREADS=1; t0=$(date +%s)
for s in $(seq 0 19); do
  while [ $(jobs -r | wc -l) -ge ${PAR:-3} ]; do sleep 2; done
  $PY scripts/pop_round.py --model pinch_allegro --N 15 --seed $s --traj results/geo/alglp_s${s}_round.npz --workers 4 --K 32 --top 8 --sampler markov \
     --kw '{"dmax": 0.03}' "$@" --out results/geo/rnd_${TAG}_s$s.json > results/geo/rnd_${TAG}_s$s.log 2>&1 &
done; wait
echo "ROUND_DONE $TAG $(( $(date +%s)-t0 )) s" >> logs/geo/prior_swap_times.log
cd /storage/ice1/5/3/gchou3/mujodico-dev/mujodico_transfer_2026-11-24/mujodico-main-dev; source pace_env.sh >/dev/null 2>&1; export JAX_PLATFORMS=cpu
for r in 0 1 2 3; do ch=$(seq -s, $r 4 19)
  .venv/bin/python $P/scripts/xfer_allegro.py --task AllegroBBarLift20H --plans "$P/results/geo/rnd_${TAG}_s{seed}_plans.npz" --seeds $ch --law honest \
     --label $TAG --top 4 --track 3 --ilc 2 --out $P/results/geo/p0_alg.jsonl > $P/logs/geo/xa_${TAG}_$r.log 2>&1 &
done; wait
echo "P0_DONE $TAG" >> $P/logs/geo/prior_swap_times.log
