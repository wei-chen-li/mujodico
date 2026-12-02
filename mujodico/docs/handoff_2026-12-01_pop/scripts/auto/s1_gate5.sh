#!/bin/bash
# S1: ipopt arm on the SAME GPU node / concurrency as the hybrid arm (label S1J), after that node's S1H groups are done.
# usage: s1_gate5.sh "S1H grp1" "S1H grp2" -- TASK:SEEDS ...
P=mujodico/docs/handoff_2026-12-01_pop; cd /storage/ice1/5/3/gchou3/mujodico-dev/mujodico_transfer_2026-11-24/mujodico-main-dev
W1=$1; W2=$2; shift 2
until grep -q "BENCH_DONE S1H $W1" $P/logs/auto/bench/done.log && grep -q "BENCH_DONE S1H $W2" $P/logs/auto/bench/done.log; do sleep 30; done
SOLVER=ipopt $P/scripts/auto/s1_gate4.sh S1J "$@"
