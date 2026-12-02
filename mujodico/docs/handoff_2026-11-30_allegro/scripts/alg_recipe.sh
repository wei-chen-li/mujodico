#!/bin/bash
# Recommended Allegro grasp / tool recipe (2026-11-30).  usage (inside a GPU allocation, repo root):
#   TASK=<dt-0.02 held task> bash alg_recipe.sh <seed list> <label> [VAR=val ...]
#   tasks: AllegroBBarLift20H, AllegroBBarPush20H, AllegroScrewdriverLift20H, AllegroSpatulaFlipLift20H,
#          AllegroBrushSweepLift20H, AllegroPenBoardT20H, AllegroBrushSweepT20H (held-tool USE tasks, horizon 300)
# 2026-11-30 11:00: HOLD_K=10 / HELD_SEL=10 by default (10-stage held window: rest-robust at dt/2 4/10 vs 0/10 with 5)
# = ABRFS (held goal + held selection + robot rest, heavy-object ramp x100 -> x10 in the first exploration, slack deadband,
#   servo-force effort) + VGUARD + quick lane (LPEC off, ITER_CAP) + all seeds in one process + export cache.
# Then score:  POS_ONLY=1 .venv/bin/python <this dir>/robust_table.py <label>   (coarse solves and POSE-robust at dt/2)
D=/storage/ice1/5/3/gchou3/mujodico-dev/mujodico_transfer_2026-11-24/mujodico-main-dev/mujodico/docs
seeds=$1; lab=$2; shift 2
case "$TASK" in *T20H) cap=${ITER_CAP:-2500};; *) cap=${ITER_CAP:-2000};; esac
HOLD_K=${HOLD_K:-10} ITER_CAP=$cap MEMFRAC=${MEMFRAC:-0.3} bash $D/handoff_2026-11-30_speed/scripts/fast.sh quick $seeds $lab \
  $D/handoff_2026-11-30_allegro/scripts/tool_fast.sh FEFF=1 HELD_SEL=${HELD_SEL:-10} "$@"
