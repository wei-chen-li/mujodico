#!/bin/bash
P=/storage/ice1/5/3/gchou3/mujodico-dev/mujodico_transfer_2026-11-24/mujodico-main-dev/mujodico/docs/handoff_2026-12-01_pop; cd $P
while pgrep -f "bash scripts/geo/q_e1[a]" >/dev/null; do sleep 30; done
D=scripts/geo/prior_swap.sh
bash $D sa1i_A results/geo/sa1i_A 0-19 A
bash $D sa1m_A results/geo/sa1m_A 0-19 A
bash $D sa1m_Y results/geo/sa1m_Y 40-79 Y
