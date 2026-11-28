#!/bin/bash
# status + scratch quota + quota errors in logs newer than 10 min
cd /storage/ice1/5/3/gchou3/mujodico-dev/mujodico_transfer_2026-11-24/mujodico-main-dev/mujodico/docs/handoff_2026-11-25_mech
date; pace-quota 2>/dev/null | grep -E "^Scratch|^Home"
echo "logs with quota errors (modified < 15 min): $(find results -name 'log_*.txt' -mmin -15 -exec grep -l 'Errno 122' {} + 2>/dev/null | wc -l)"
for d in cr ed eb6 eb4 eb5 st; do python3 scripts/rows.py results/$d/logs 2>/dev/null; done | cut -c1-500
