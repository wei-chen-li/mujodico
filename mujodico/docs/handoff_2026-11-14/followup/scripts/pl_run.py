"""Run PricedMS (priced_ms.py; METHOD=lms for priced_lms.PricedLMS) over seeds; held initial state, zero controls, one start.
usage: pl_run.py <Task> <a:b> <label> <out.jsonl> ['<PricedLMS kwargs json>']
Row metrics: plan goal error, true-law open-loop goal error (controls replayed under the
unsmoothed MJX law, no ghost), TVLQR-tracked goal error, final ghost fraction."""
import os, sys, json, time
import numpy as np
import jax, jax.numpy as jp
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from mujodico.examples.benchmark_ippas import make_task
from mujodico.examples.methods import IppasLiftedMultipleShooting, util
import hard_tasks  # noqa: F401
import lqr_eval
if os.environ.get('METHOD', 'ms') == 'lms':
  from priced_lms import PricedLMS as Method
else:
  from priced_ms import PricedMS as Method

name, rng_, label, out = sys.argv[1:5]
kw = json.loads(sys.argv[5]) if len(sys.argv) > 5 else {}
a, b = (int(v) for v in rng_.split(':')) if ':' in rng_ else (int(rng_), int(rng_) + 1)
kw.setdefault('verbose', bool(int(os.environ.get('VERB', '0'))))
method = None
for seed in range(a, b):
  task = make_task(name, seed)
  if method is None:
    method = Method(task, **kw)
    truem = IppasLiftedMultipleShooting(task)                       # unsmoothed-law replay
    lin = IppasLiftedMultipleShooting(task, far_field_margin=0.01, match_lookahead=True)
  else:
    method.update(task); truem.update(task); lin.update(task)
  sc = lambda x: float(util.state_cost(task.Q, task.x_goal, x, task.quaternion_w_idxs))
  def probe(xs, us):
    xt, _ = truem.rollout(xs[0], us, 0.0)
    return sc(xt[-1]) if np.isfinite(xt).all() else float('inf')
  tic = time.perf_counter()
  r = method.solve(probe=probe)
  t = time.perf_counter() - tic
  xs, us = r['xs'], r['us']
  true_goal = r['hist'][-1]['probe']
  sm = r['hist'][-1]['smoothing']
  xc = lqr_eval.tvlqr_true(lin, truem, task, xs, us, lin.transcription.contact_smoothing * sm)
  lqr_goal = sc(xc[-1]) if np.isfinite(xc).all() else float('inf')
  h = r['hist']
  lqr_best = None
  if r.get('best'):
    bb = r['best']
    xb = lqr_eval.tvlqr_true(lin, truem, task, bb['xs'], bb['us'], lin.transcription.contact_smoothing * bb['smoothing'])
    lqr_best = sc(xb[-1]) if np.isfinite(xb).all() else float('inf')
  row = dict(task=name, label=label, seed=seed, goal=h[-1]['goal'], ok=h[-1]['goal'] < 0.01,
             true_goal=true_goal, true_ok=true_goal < 0.01, lqr_goal=lqr_goal, lqr_ok=lqr_goal < 0.01,
             best_true=min(q['probe'] for q in h), lqr_best=lqr_best, best_phase=(r.get('best') or {}).get('phase'), ghost_frac=h[-1]['ghost_frac'], resid=h[-1].get('resid', h[-1].get('defect')),
             rho_crit=r['rho_crit'], nA=sum(q['tag'] == 'A' for q in h), nB=sum(q['tag'] == 'B' for q in h),
             it=r['iterations'], time=t, hist=h, cfg={k: v for k, v in method.cfg.items() if k != 'verbose'})
  print(json.dumps({k: (round(v, 5) if isinstance(v, float) else v) for k, v in row.items() if k not in ('hist', 'cfg')}), flush=True)
  sd = os.environ.get('SAVE_DIR')
  if sd:
    os.makedirs(sd, exist_ok=True)
    np.savez(f'{sd}/{label}_{name}_{seed}.npz', xs=xs, us=us, ghost=r['ghost'])
  with open(out, 'a') as f:
    f.write(json.dumps(row) + '\n')
