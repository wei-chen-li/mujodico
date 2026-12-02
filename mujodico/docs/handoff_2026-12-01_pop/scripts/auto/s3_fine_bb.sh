#!/bin/bash
# S3: dt/2 robustness of the stored backbone solutions (reference for the S3 table)
cd /storage/ice1/5/3/gchou3/mujodico-dev/mujodico_transfer_2026-11-24/mujodico-main-dev; source pace_env.sh >/dev/null 2>&1; export JAX_PLATFORMS=cpu OMP_NUM_THREADS=1
P=mujodico/docs/handoff_2026-12-01_pop; V=mujodico/docs/handoff_2026-11-22/results/vcycle/plans; O=$P/results/auto/s3pol/fine_backbone.jsonl
F=".venv/bin/python $P/scripts/auto/s3_fine.py"
$F GN2W6 PushBox2d 0,1,2,3,4,5 $V >> $O 2>/dev/null &
$F S3BB PushBox2d 6,7 >> $O 2>/dev/null &
$F GN2W6 PushSphere2d 0,1,2,3,4,5,6,7 $V >> $O 2>/dev/null &
$F TW6 PushT2dHard 0,1,2,3,4,5,6,7 $V >> $O 2>/dev/null &
wait
