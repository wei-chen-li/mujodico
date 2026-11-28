#!/bin/bash
# extract plans of the given archives to node /tmp and run juggle_stats over all of them
W=/tmp/$USER/jug; rm -rf $W; mkdir -p $W/p
for f in /storage/ice1/5/3/gchou3/mujodico-dev/mujodico_transfer_2026-11-24/mujodico-main-dev/mujodico/docs/handoff_2026-11-24_pace/results/node_archives/*{conf,dose,wave2,geoconf,geo_,pol3,cjk}*.tgz; do tar xzf $f -C $W --wildcards '*/plans/*.npz' 2>/dev/null; done
find $W -name '*.npz' -path '*plans*' -exec mv {} $W/p/ \; 
ls $W/p | wc -l
cd /storage/ice1/5/3/gchou3/mujodico-dev/mujodico_transfer_2026-11-24/mujodico-main-dev/mujodico/docs/handoff_2026-11-24_pace/scripts
bash py1.sh juggle_stats.py $W/p KJ1,KJ1c,KJ1v,KJ3,KJ03,K03c,P3KJ1 0:40 GripperCubeLift &
bash py1.sh juggle_stats.py $W/p CKJ1,CK03,CK03c,CJK,CB0 0:40 GripperCapsuleLift &
wait
