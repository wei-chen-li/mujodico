#!/bin/bash
# usage: gateN.sh (gateA.sh on LFV=next) <label> [ENV=VAL ...]  -- gateK.sh (vgate set + knob + AllegroPen x2 + AllegroCube 0:2) on the BENCH driver
# (LFV=bench: lfddp_v_bench.py with the 2026-11-26 patience flags) with extra solver flags from $EXTRA
# e.g. EXTRA="--ip-guard 1 --ip-cap-first 160 --handoff-from auto" gateA.sh GA
# 2026-11-26: uses vplfA.sh / vgateA.sh, where $EXTRA overrides the class flags (GA1 ran with the class --handoff-from)
source /storage/ice1/5/3/gchou3/mujodico-dev/mujodico_transfer_2026-11-24/mujodico-main-dev/pace_env.sh
L=$1; shift; for e in "$@"; do export "$e"; done
export LFV=next HFA=${HFA-auto}   # 2026-11-26 staged exploration: ported copy lfddp_v_bench_next.py (A* hand-off default as for bench)
H=/storage/ice1/5/3/gchou3/mujodico-dev/mujodico_transfer_2026-11-24/mujodico-main-dev/mujodico/docs/handoff_2026-11-22
export SCRIPT=../../handoff_2026-11-23_bench/scripts/plfv.py
V="$(cat $H/results/vcycle/V14flags.txt) $EXTRA"
echo "gateA $L: LFV=$LFV flags: $V"
( LOGSUF=_p1 /storage/ice1/5/3/gchou3/mujodico-dev/mujodico_transfer_2026-11-24/mujodico-main-dev/mujodico/docs/handoff_2026-11-25_mech/scripts/vplfA.sh AllegroPen 0:1 ${L}p1 gateO.jsonl $V | tail -1 | sed "s/^/pen1: /"
  LOGSUF=_p2 /storage/ice1/5/3/gchou3/mujodico-dev/mujodico_transfer_2026-11-24/mujodico-main-dev/mujodico/docs/handoff_2026-11-25_mech/scripts/vplfA.sh AllegroPen 0:1 ${L}p2 gateO.jsonl $V | tail -1 | sed "s/^/pen2: /"
  /storage/ice1/5/3/gchou3/mujodico-dev/mujodico_transfer_2026-11-24/mujodico-main-dev/mujodico/docs/handoff_2026-11-25_mech/scripts/vplfA.sh AllegroCube 0:2 ${L} gateO.jsonl $V | tail -1 | sed "s/^/cube: /" ) &
/storage/ice1/5/3/gchou3/mujodico-dev/mujodico_transfer_2026-11-24/mujodico-main-dev/mujodico/docs/handoff_2026-11-25_mech/scripts/vgateA.sh $L gateO.jsonl $V
wait; echo ALLDONE
