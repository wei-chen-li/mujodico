#!/bin/bash
# status of all 2026-11-26 patience/curvature arms
cd /storage/ice1/5/3/gchou3/mujodico-dev/mujodico_transfer_2026-11-24/mujodico-main-dev/mujodico/docs/handoff_2026-11-25_mech
python3 scripts/rows.py results/{pa,c4,eb1,cf,ea2,eb2,eb3,eb4,eb5,eb6,ed,gn,st,al,cr,c5,gate}/logs 2>/dev/null
