"""Final comparison table: two runs of each solver over the benchmark set (results/lfddp/final.jsonl).
usage: final_table.py"""
import json
import numpy as np
R = '/storage/ice1/5/3/gchou3/mujodico-dev/mujodico_transfer_2026-11-24/mujodico-main-dev/mujodico/docs/handoff_2026-11-22/results/lfddp/final.jsonl'
rs = [json.loads(l) for l in open(R) if l.strip()]
tasks = ['FingersSphere2dRandomizedHardLong', 'FingersSphere2dRandomized', 'PushSphere2d', 'PushSphere2dHard',
         'AllegroBallTableHard', 'PushMultiSphere2d', 'PushBox2d', 'PushSquareKnobTable']
for solver in ('PIP4F', 'PLF'):
  print(f'== {solver}')
  tot = {}
  for t in tasks:
    cells = []
    for run in 'ab':
      x = [r for r in rs if r['label'] == solver + run and r['task'] == t]
      if not x:
        cells.append('-'); continue
      xs = [r for r in x if r['seed'] > 0]
      ok = sum(r['true_ok'] for r in x)
      if t != 'PushSquareKnobTable':
        tot[run] = tot.get(run, 0) + ok
      miss = [(r['seed'], round(r['true_goal'], 3)) for r in x if not r['true_ok']]
      cells.append(f"{ok}/{len(x)} med {np.median([r['time'] for r in xs]):.2f}s" + (f' miss {miss}' if miss else ''))
    print(f'  {t[:26]:26s} ' + ' | '.join(cells))
  print('  gate total (90):', tot)
