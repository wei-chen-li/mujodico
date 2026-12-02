#!/bin/bash
P=/storage/ice1/5/3/gchou3/mujodico-dev/mujodico_transfer_2026-11-24/mujodico-main-dev/mujodico/docs/handoff_2026-12-01_pop; cd $P
PAR=2 bash scripts/geo/tool_planb.sh AllegroPenBoardLift pen PENLP
PAR=2 bash scripts/geo/tool_planb.sh AllegroBrushSweepLift brush BRLP
