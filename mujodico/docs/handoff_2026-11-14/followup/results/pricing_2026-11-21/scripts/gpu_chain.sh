#!/bin/bash
# Wait for the other session's queue (q29.sh, pid 3924279) to exit, then run Tests 1 and 3 on the GPU in 3 lanes.
SP=$(dirname $(readlink -f $0)); cd $SP
while kill -0 3924279 2>/dev/null; do sleep 20; done
while pgrep -f 'wvcp.py' > /dev/null; do sleep 20; done
date > $SP/runs/gpu_start.txt
FH=FingersSphere2dRandomizedHardLong
t3() { python3 mkspec.py $FH 0:24 B001 | sed "s/|B001|/|M$1|/" | RUN_MARGIN_W=$1 ./lane.sh runs/t3.jsonl $SP/xp_margin.py; }
( python3 mkspec.py PushSquareKnobTable 0:20 | ./lane.sh runs/t1.jsonl; t3 0.01; t3 1 ) &
( python3 mkspec.py FingersSphere2dRandomized 0:24 | ./lane.sh runs/t1.jsonl; t3 0.1 ) &
( python3 mkspec.py $FH 0:24 | ./lane.sh runs/t1.jsonl ) &
wait
date > $SP/runs/gpu_done.txt
echo GPU CHAIN DONE
