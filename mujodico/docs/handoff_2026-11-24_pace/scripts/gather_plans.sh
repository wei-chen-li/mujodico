#!/bin/bash
# usage (on a node): gather_plans.sh [dest]  -- every stored plan npz (results/closure/plans_* and node_archives/*.tgz plans/)
# into ONE node-local dir (default /tmp/$USER/mh_plans), first copy wins (stored dirs first); also all rows into rows_all.jsonl.
# Scratch has a file-count quota: never extract archives there.
D=/storage/ice1/5/3/gchou3/mujodico-dev/mujodico_transfer_2026-11-24/mujodico-main-dev/mujodico/docs/handoff_2026-11-24_pace/results
O=${1:-/tmp/$USER/mh_plans}; mkdir -p $O/plans $O/tmp
for d in $D/closure/plans_*; do cp -n $d/*.npz $O/plans/ 2>/dev/null; done
: > $O/rows_all.jsonl
for f in $D/node_archives/*.tgz; do
  rm -rf $O/tmp/*; tar xzf $f -C $O/tmp 2>/dev/null
  find $O/tmp -path '*/plans/*.npz' -exec cp -n {} $O/plans/ \;
  find $O/tmp -name '*.jsonl' -not -name 'queue*' -exec cat {} \; | grep '^{' >> $O/rows_all.jsonl
done
rm -rf $O/tmp; ls $O/plans | wc -l; wc -l < $O/rows_all.jsonl
