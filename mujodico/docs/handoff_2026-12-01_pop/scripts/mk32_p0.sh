#!/bin/bash
P=/storage/ice1/5/3/gchou3/mujodico-dev/mujodico_transfer_2026-11-24/mujodico-main-dev/mujodico/docs/handoff_2026-12-01_pop; cd $P
until [ $(ls results/e2/mk32_N15_d03_s*.json 2>/dev/null | wc -l) -ge 20 ]; do sleep 20; done
python3 - <<'PY'
import re
p='scripts/pop_round.py'; s=open(p).read()
PY
bash scripts/e3_p0.sh mk32_N15_d03 MK32P0 --top 8
