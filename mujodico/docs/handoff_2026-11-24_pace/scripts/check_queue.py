"""Run plan_check (E0.1) on every PLF-V row of a node-local queue dir and write <dir>/checked.jsonl (compact rows:
label, task, seed, true_goal, ok, time, its, lpec rounds, check of the incumbent `us` and of the working plan `us_work`).
usage: python check_queue.py <RESDIR> [<RESDIR> ...]"""
import os, sys, json, glob
os.environ.setdefault('JAX_PLATFORMS', 'cpu')
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, '..', '..', 'handoff_2026-11-23_bench', 'scripts'))
import numpy as np
import bench_tasks as T
import plan_check as PC

for D in sys.argv[1:]:
  out = []
  for f in glob.glob(os.path.join(D, '*.jsonl')):
    if f.endswith('checked.jsonl'):
      continue
    for l in open(f):
      if not l.startswith('{'):
        continue
      r = json.loads(l)
      p = os.path.join(D, 'plans', f"{r['label']}_{r['task']}_{r['seed']}.npz")
      c = dict(task=r['task'], label=r['label'], seed=r['seed'], true_goal=r['true_goal'], true_ok=r['true_ok'], time=r['time'],
               it=r['it'], ip_its=r['ip_its'], reason=r['reason'], cycles=r.get('cycles'), lpec_rounds=len(r.get('lpec') or []),
               timing=r.get('timing'), file=os.path.basename(f))
      if os.path.exists(p):
        P = np.load(p); t = T.TASKS[r['task']](r['seed'])
        c['check'] = list(PC.check(t, P['us'])['objects'].values())[0]
        if 'us_work' in P:
          cw = PC.check(t, P['us_work']); c['check_work'] = list(cw['objects'].values())[0]; c['work_goal'] = cw['true_goal']
      c['carried_ok'] = bool(c['true_ok'] and c.get('check', {}).get('carried') and c.get('check', {}).get('valid'))
      out.append(c); print(json.dumps(c), flush=True)
  with open(os.path.join(D, 'checked.jsonl'), 'w') as fh:
    for c in out:
      fh.write(json.dumps(c) + '\n')
