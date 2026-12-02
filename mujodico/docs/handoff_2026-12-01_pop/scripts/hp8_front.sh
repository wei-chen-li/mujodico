#!/bin/bash
# HP8 R2P front end for one old 2D task: REL (hp8_root.py: x0-pinned MPCSolver, one build) for seeds a:b, then RND+MFX per
# seed (hp8_round.py, K 32, 12 local-search rounds) as soon as the seed's moments exist.
# usage: hp8_front.sh <model> <N> <a> <b> <tag> [sampler: pt | markov]
P=/storage/ice1/5/3/gchou3/mujodico-dev/mujodico_transfer_2026-11-24/mujodico-main-dev/mujodico/docs/handoff_2026-12-01_pop
PY=/storage/ice1/5/3/gchou3/tap_sos_jax_paper/.venv/bin/python
M=$1; N=$2; A=$3; B=$4; TAG=$5; SMP=${6:-markov}; W=${W:-6}
cd $P/scripts; export JAX_ENABLE_X64=1 XLA_PYTHON_CLIENT_PREALLOCATE=false
RD=$P/results/hp8/root_$TAG; OD=$P/results/hp8/rnd_$TAG; mkdir -p $RD $OD
echo "front $TAG $M N=$N seeds $A:$B sampler $SMP host $(hostname) $(date +%T)"
( /usr/bin/time -v $PY hp8_root.py --model $M --N $N --seeds $A:$B --out $RD 2>&1 | grep -E 'BUILD|RESULT|Maximum res|Elapsed|Error|rror' | cut -c1-900 ) &
for s in $(seq $A $((B-1))); do
  R=$RD/N${N}_s${s}_round.npz; O=$OD/N${N}_s$s.json
  until [ -f $R ]; do sleep 10; done; sleep 2
  [ -f $O ] && continue
  echo "seed $s round start $(date +%T)"
  if [ $SMP = pt ]; then
    HP8_PT=1 JAX_PLATFORMS=cpu OMP_NUM_THREADS=1 $PY hp8_round.py --model $M --N $N --seed $s --traj $R --K 32 --rounds 12 --budget 900 --workers $W --out $O 2>&1 | grep -E 'RESULT|Error|rror' | cut -c1-600
  else
    JAX_PLATFORMS=cpu OMP_NUM_THREADS=1 $PY hp8_round.py --model $M --N $N --seed $s --traj $R --sampler markov --K 32 --rounds 12 --budget 900 --workers $W --out $O 2>&1 | grep -E 'RESULT|markov:|Error|rror' | cut -c1-600
  fi
done
wait; echo "front $TAG done $(date +%T)"
