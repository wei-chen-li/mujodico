#!/bin/bash
# E3 rounding: every finished e3 root (5 pilot seeds) -> markov K32 top 8 in the CELL model of the same detail level
# (merged priors mapped by merge_prior.py) -> LIFT-HELD / feasible fraction. No P0 (detail sweep is about the oracle).
P=/storage/ice1/5/3/gchou3/mujodico-dev/mujodico_transfer_2026-11-24/mujodico-main-dev/mujodico/docs/handoff_2026-12-01_pop; cd $P
PY=/storage/ice1/5/3/gchou3/tap_sos_jax_paper/.venv/bin/python; export JAX_PLATFORMS=cpu OMP_NUM_THREADS=1
for f in results/geo/e3_*_d*.jsonl; do
  TAG=$(basename $f .jsonl); FR=$(echo $TAG | cut -d_ -f2); SD=${TAG##*_d}
  [ -e results/geo/rnd_${TAG}_s4.json ] && continue
  [ $(ls results/geo/${TAG}_s*_round.npz 2>/dev/null | wc -l) -lt 5 ] && continue
  KC="{\"dmax\": 0.03, \"pad_dz\": 0.02, \"subdiv\": $SD}"; TR=results/geo/$TAG
  if [ $FR = merged ]; then $PY scripts/geo/merge_prior.py --in results/geo/$TAG --out results/geo/${TAG}_map --seeds 0-4 --kw "$KC" --cell-model gen_pinch; TR=results/geo/${TAG}_map; fi
  for s in 0 1 2 3 4; do
    while [ $(jobs -r | wc -l) -ge ${PAR:-2} ]; do sleep 2; done
    $PY scripts/geo/round_geo.py --model gen_pinch --N 15 --seed $s --traj ${TR}_s${s}_round.npz --workers 4 --K 32 --top 8 --sampler markov \
       --kw "$KC" --out results/geo/rnd_${TAG}_s$s.json > results/geo/rnd_${TAG}_s$s.log 2>&1 &
  done; wait
done
