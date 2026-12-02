#!/bin/bash
# usage: chain_allegro.sh <a:b> -- ABRFS from scratch (ABFS0), then one restart from its own plan (ABFS1), same GPU process type
r=$1
D=/storage/ice1/5/3/gchou3/mujodico-dev/mujodico_transfer_2026-11-24/mujodico-main-dev; L=$D/mujodico/docs/handoff_2026-11-29_local/scripts; G=$D/mujodico/docs/handoff_2026-11-29_pace/results/gpu
bash $L/allegro_abrrs.sh $r ABFS0 FEFF=1 RESDIR=$G MEMFRAC=0.1
XFLAGS="--from-us $G/plans/ABFS0_AllegroBarLiftH_{seed}.npz" bash $L/allegro_abrrs.sh $r ABFS1 FEFF=1 RESDIR=$G MEMFRAC=0.1
