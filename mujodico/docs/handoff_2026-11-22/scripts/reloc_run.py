"""E2: relocation pipeline (reloc_lms.RelocLMS.pipeline) on verified misses of saved discovery plans.
usage: reloc_run.py <Task> <a:b> <label> <out.jsonl> <plan_dir> <plan_label> ['<RelocLMS kwargs json>' ['<pipeline kwargs json>']]
Discovery = the saved one-start plan (E0a, B001).  Verified hit -> returned as is."""
import os, sys, json, time
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, '/storage/ice1/5/3/gchou3/mujodico-dev/mujodico_transfer_2026-11-24/mujodico-main-dev/mujodico/docs/handoff_2026-11-14/followup/scripts')
from mujodico.examples.benchmark_ippas import make_task
from mujodico.examples.methods import util
import hard_tasks  # noqa
from reloc_lms import RelocLMS

name, rng_, label, out, pdir, plabel = sys.argv[1:7]
kw = json.loads(sys.argv[7]) if len(sys.argv) > 7 else {}
pkw = json.loads(sys.argv[8]) if len(sys.argv) > 8 else {}
kw.setdefault('verbose', True)
a, b = (int(v) for v in rng_.split(':'))
J = lambda o: o.item() if hasattr(o, 'item') else (o.tolist() if hasattr(o, 'tolist') else str(o))
R = None
for seed in range(a, b):
  task = make_task(name, seed)
  if R is None:
    R = RelocLMS(task, **kw)
  else:
    R.update(task)
  us = np.load(f'{pdir}/{plabel}_{name}_{seed}.npz')['us']
  X, _ = R.roll(task.x_0, us, None, 0.0, full=True)
  g0 = R.goal_of(X[-1])
  row = dict(task=name, label=label, seed=seed, disc_true=g0)
  print(f'seed {seed} discovery true-law goal {g0:.4f}', flush=True)
  if g0 < 0.01:
    row.update(true_goal=g0, true_ok=True, invoked=False, time=0.0, it=0)
  else:
    r = R.pipeline(X, us, **pkw)
    best = r.get('best') or {}
    tg = best.get('true_goal', g0)
    if tg > g0:   # never worse than the discovery plan
      tg = g0
    hist = r['hist']
    row.update(true_goal=tg, true_ok=bool(tg < 0.01), invoked=True, rho_crit=r['rho_crit'], f_ref=r['f_ref'],
               A_reached=r.get('A_reached'), B_clean=r.get('B_clean'), note=r.get('note'),
               nA=sum(h['tag'] == 'A' for h in hist), nB=sum(h['tag'].startswith('B') for h in hist),
               best_phase=best.get('phase'), best_tag=hist[best['phase']]['tag'] if best else None,
               min_share_goal=min([h['share'] for h in hist if h['goal'] < 0.01] or [None], key=lambda v: 9 if v is None else v),
               time=r.get('time'), it=r.get('iterations'), hist=hist)
    sd = os.environ.get('SAVE_DIR')
    if sd and best:
      os.makedirs(sd, exist_ok=True)
      np.savez(f'{sd}/{label}_{name}_{seed}.npz', xs=best['xs'], us=best['us'], rs=best['rs'])
  print(json.dumps({k: v for k, v in row.items() if k != 'hist'}, default=J), flush=True)
  with open(out, 'a') as fo:
    fo.write(json.dumps(row, default=J) + '\n')
