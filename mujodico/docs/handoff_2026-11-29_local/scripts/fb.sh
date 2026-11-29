#!/bin/bash
# capsule-on-fixed-B stack, held goal + held selection.  usage: fb.sh <a:b> <label> <mode K|A> [VAR=val ...]
#   K = KHCLF recipe (heavy x100 capsule in stage 1, last-iterate switch, fixes);  A = plain A* (no staged planning model)
r=$1; lab=$2; mode=$3; shift 3
D=/storage/ice1/5/3/gchou3/mujodico-dev/mujodico_transfer_2026-11-24/mujodico-main-dev; cd $D; S=mujodico/docs/handoff_2026-11-25_mech/scripts
R=$D/mujodico/docs/handoff_2026-11-29_local/results/cpu
COMMON="HELD_SEL=5 HELD_ROBOT=1 HOLD_ROBOT=1 JAX_PLATFORMS=cpu LFV=dumprs IP_TRACE=1 RESDIR=$R"
if [ "$mode" = K ]; then
  env $COMMON PB_CLEAN=1 STAGE2_FIX=1 STAGE2_SRC=last FCAP=0.5 FCAP_STAGE=2 STAGE2_SIM=1 PLAN_MODEL=GripperCapsuleStackFBHHeavy100 \
    PLAN_STAGE=2 BLUR_SCHED=1:320:100 "$@" bash $S/run_dump.sh GripperCapsuleStackFBH $r $lab c.jsonl \
    --ip-guard 1 --ip-cap-first 330 --ip-guard-tau 0.3 --handoff-from autobest --effort-amax 0.1 --effort-act 6,7 --ip-reproject 8
else
  env $COMMON PB_CLEAN=1 "$@" bash $S/run_dump.sh GripperCapsuleStackFBH $r $lab c.jsonl \
    --ip-guard 1 --ip-cap-first 330 --ip-guard-tau 0.3 --handoff-from autobest
fi
