#!/bin/bash
# S3: hooks leave the free-body tasks unchanged: auto_e2e.py with the hooks (scripts/auto, S3HK_A) vs the pre-hook copies
# (scripts/auto_s3pre, S3HK_B), same arguments as bench.sh; compare the rows in results/auto/bench.jsonl.
cd /storage/ice1/5/3/gchou3/mujodico-dev/mujodico_transfer_2026-11-24/mujodico-main-dev; source pace_env.sh >/dev/null 2>&1; export JAX_PLATFORMS=cpu OMP_NUM_THREADS=1 PYTHONUNBUFFERED=1 AUTO_BATCH=0 AUTO_WORKERS=1
P=mujodico/docs/handoff_2026-12-01_pop; mkdir -p $P/logs/auto/s3
for it in GripperCubeLift:40 GripperCubeLift:41 AllegroPenBoardLift20:0 AllegroPenBoardLift20:1; do
  for v in A:auto_s3hk B:auto_s3pre; do L=S3HK_${v%%:*}; D=${v#*:}
    .venv/bin/python $P/scripts/$D/auto_e2e.py $it --label $L --cand 256 --try 4 --top 2 > $P/logs/auto/s3/${L}_${it/:/_}.log 2>&1 &
  done
done; wait
echo "S3HK_DONE" >> $P/logs/auto/bench/done.log
