#!/bin/bash
repo=$(git -C "$(dirname "${BASH_SOURCE[0]}")" rev-parse --show-toplevel) || exit 1
# Debug lane (2026-11-30 speed handoff).  Wraps an existing recipe wrapper so recipes stay defined in one place.
#
# usage: fast.sh <mode> <seed list> <label> <wrapper> [wrapper's own args after <range> <label>] [VAR=val ...]
#   mode    census : stop after the first exploration's hand-off (STOP_FIRST) -- the discovery checkpoint
#           quick  : short + ITER_CAP (hard cap on IP + LFDDP iterations, default = q98 of historical iterations-to-solve
#                    for the task family: cube lift 900, cube stack/carry 1050, capsule 650, Allegro 1100, other 600;
#                    loses ~2% of solves, cuts ~50% of gripper compute -- handoff_2026-11-30_speed/HANDOFF_SPEED.md)
#           short  : full solve, LPEC off (LPEC_MAXR=0)
#           full   : full solve exactly as the recipe (only the process-level speedups below)
#   seeds   comma list, e.g. 0,3,7,11 -- ALL seeds run in ONE process (compile once; SEEDS overrides the wrapper's range)
#   wrapper fpj_range.sh | full_khclf.sh | allegro_abrrs.sh | any wrapper whose args start "<range-or-seed> <label>"
# examples:
#   TASK=GripperBlockD30G3H PLAN_MODEL=GripperBlockD30G3HM03 fast.sh census 0,1,2,3 DK3L_c fpj_range.sh
#   TASK=GripperCubeStackSymH fast.sh short 1,5,14 SHK0_s full_khclf.sh HELD_SEL=5 HELD_ROBOT=1 HOLD_ROBOT=1 \
#        PLAN_MODEL=GripperCubeStackSymHHeavy100
#   fast.sh short 40,41,42,43 ABFS0_s allegro_abrrs.sh FEFF=1 MEMFRAC=0.1
# Process-level speedups in every mode (no change to the algorithm):
#   EXPORT_PATCHED=1 (export cache on for patched runs, salted key -- export_salt.py), one process for all seeds.
# Set KEEP_LPEC=1 to keep LPEC in short mode; DRYRUN=1 prints the command.
mode=$1; seeds=$2; lab=$3; wr=$4; shift 4
D=$repo/mujodico/docs
W=$(ls $D/handoff_2026-11-30_speed/scripts/$wr $D/handoff_2026-11-29_pace/scripts/$wr $D/handoff_2026-11-29_local/scripts/$wr $D/handoff_2026-11-29_tools/scripts/$wr 2>/dev/null | head -1)
[ -z "$W" ] && [ -e "$wr" ] && W=$wr
[ -z "$W" ] && { echo "fast.sh: wrapper $wr not found"; exit 2; }
s0=${seeds%%,*}; sN=${seeds##*,}
case $wr in full_khclf.sh|census_khclf.sh) rng=$s0;; *) rng=$s0:$((sN + 1));; esac
export SEEDS=$seeds EXPORT_PATCHED=${EXPORT_PATCHED-1}
case $mode in
  census) export STOP_FIRST=1 STOP_FIRST_MULTI=1;;
  short)  [ "$KEEP_LPEC" = 1 ] || export LPEC_MAXR=0;;
  quick)  [ "$KEEP_LPEC" = 1 ] || export LPEC_MAXR=0
          if [ -z "$ITER_CAP" ]; then case "${TASK:-$wr}" in
            GripperCubeLift*) ITER_CAP=900;; GripperCubeS*|GripperCubeC*) ITER_CAP=1050;; GripperCaps*) ITER_CAP=650;;
            Allegro*|allegro*) ITER_CAP=1100;; *) ITER_CAP=600;; esac; fi
          export ITER_CAP;;
  full)   ;;
  *) echo "fast.sh: mode census|quick|short|full"; exit 2;;
esac
echo "fast.sh $mode seeds=$seeds label=$lab wrapper=$W range=$rng EXPORT_PATCHED=$EXPORT_PATCHED LPEC_MAXR=${LPEC_MAXR-} ITER_CAP=${ITER_CAP-}" >&2
# wrappers put their own RESDIR before "$@": forward the caller's RESDIR as an argument so it wins
[ -n "$RESDIR" ] && set -- "$@" RESDIR=$RESDIR
[ "$DRYRUN" = 1 ] && { echo bash $W $rng $lab "$@"; exit 0; }
exec bash $W $rng $lab "$@"
