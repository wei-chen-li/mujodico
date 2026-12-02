#!/bin/bash
# S1: hybrid (S1H2) then ipopt (S1J2) on the same node and concurrency.  usage: s1_gate6.sh TASK:SEEDS ...
P=mujodico/docs/handoff_2026-12-01_pop; cd /storage/ice1/5/3/gchou3/mujodico-dev/mujodico_transfer_2026-11-24/mujodico-main-dev
SOLVER=hybrid $P/scripts/auto/s1_gate4.sh S1H2 "$@"
SOLVER=ipopt $P/scripts/auto/s1_gate4.sh S1J2 "$@"
