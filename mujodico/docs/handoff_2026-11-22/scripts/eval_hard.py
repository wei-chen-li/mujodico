"""Hard-task benchmark table: re-simulate every saved plan under the true law and report the goal and the
minimum link clearance along the true trajectory (tasks with a clearance_spec), per method and task.
usage: eval_hard.py <rows.jsonl> <plans_dir>"""
import sys, json, os
from collections import defaultdict
import numpy as np
H_ = '/storage/ice1/5/3/gchou3/mujodico-dev/mujodico_transfer_2026-11-24/mujodico-main-dev/mujodico/docs'
sys.path.insert(0, H_ + '/handoff_2026-11-22/scripts'); sys.path.insert(0, H_ + '/handoff_2026-11-14/followup/scripts')
import jax, jax.numpy as jp
from mujodico.examples.benchmark_ippas import make_task
from mujodico.examples.methods import IppasLiftedMultipleShooting, util
from mujodico.examples.methods.ippas_lifted_multiple_shooting import clearance_fn
import hard_tasks  # noqa
import extra_tasks  # noqa

rows_f, plans = sys.argv[1:3]
rows = [json.loads(l) for l in open(rows_f) if l.strip()]
cache = {}
out = defaultdict(list)
for r in rows:
  t, lab, seed = r['task'], r['label'], r['seed']
  f = f'{plans}/{lab}_{t}_{seed}.npz'
  if not os.path.exists(f):
    continue
  task = make_task(t, seed)
  if t not in cache:
    truem = IppasLiftedMultipleShooting(task)
    cs = getattr(task, 'clearance_spec', None)
    cache[t] = (truem, jax.jit(jax.vmap(clearance_fn(task.model, cs))) if cs else None)
  else:
    cache[t][0].update(task)
  truem, clr = cache[t]
  us = np.load(f)['us']
  X, _ = truem.rollout(task.x_0, us, 0.0)
  Qm = getattr(task, 'metric_Q', task.Q)
  g = float(util.state_cost(Qm, task.x_goal, X[-1], task.quaternion_w_idxs)) if np.isfinite(X).all() else np.inf
  mc = float(np.asarray(clr(jp.asarray(X))).min()) if clr is not None else np.nan
  out[(t, lab)].append(dict(seed=seed, goal=g, ok=g < 0.01, clear=mc, clear_ok=(np.isnan(mc) or mc >= -1e-3),
                            time=r['time'], it=r.get('it')))
print(f'{"task":22s} {"method":10s} {"ok":>5s} {"ok+clear":>8s} {"t med":>6s} {"goal per seed":s}')
for (t, lab), v in sorted(out.items()):
  ok = sum(q['ok'] for q in v); okc = sum(q['ok'] and q['clear_ok'] for q in v)
  tm = np.median([q['time'] for q in v])
  gs = ' '.join(f"{q['goal']:.3f}" + ('' if q['clear_ok'] else f"(clr {q['clear']*1e3:.0f}mm)") for q in sorted(v, key=lambda q: q['seed']))
  print(f'{t[:22]:22s} {lab:10s} {ok:2d}/{len(v):<2d} {okc:5d}/{len(v):<2d} {tm:6.1f} {gs}')
