"""Table of baseline results: per (label, task): solved / robust / n, median r, median solve time, errors.

  python summarize.py [results/*.jsonl ...]       (default: every jsonl in ../results)
"""
import glob
import json
import os
import sys
from collections import defaultdict

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))


def main():
  files = sys.argv[1:] or sorted(glob.glob(os.path.join(HERE, '..', 'results', '*.jsonl')))
  G = defaultdict(dict)
  for f in files:
    for l in open(f):
      if not l.strip():
        continue
      r = json.loads(l)
      G[(r.get('label', r.get('method')), r['task'])][r['seed']] = r    # last row per seed wins
  print(f'{"label":22s} {"task":34s} {"solved":>7s} {"robust":>7s} {"n":>3s} {"med r":>9s} {"med t(s)":>9s} {"err":>4s}')
  for (lab, task), R in sorted(G.items()):
    rows = list(R.values())
    ok = [r for r in rows if 'error' not in r]
    s = sum(bool(r.get('success')) for r in ok)
    rb = sum(bool(r.get('robust')) for r in ok)
    mr = np.median([r['r'] for r in ok]) if ok else float('nan')
    mt = np.median([r['solve_s'] for r in ok]) if ok else float('nan')
    print(f'{lab:22s} {task:34s} {s:7d} {rb:7d} {len(rows):3d} {mr:9.4f} {mt:9.1f} {len(rows) - len(ok):4d}')


if __name__ == '__main__':
  main()
