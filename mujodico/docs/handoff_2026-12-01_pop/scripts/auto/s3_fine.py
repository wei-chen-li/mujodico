"""S3: judge saved controls (base law) at dt and dt/2. usage: s3_fine.py LABEL TASK SEEDS(csv) [dir]  -> one JSON row per seed."""
import os, sys, json
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path[:0] = [HERE, os.path.join(os.path.dirname(HERE), 'geo')]
import numpy as np
import xfer_tool  # noqa: F401
import chain
from scene import load_task
from simtools import sim_true, metric
L, nm, seeds = sys.argv[1], sys.argv[2], [int(x) for x in sys.argv[3].split(',')]
D = sys.argv[4] if len(sys.argv) > 4 else 'mujodico/docs/handoff_2026-12-01_pop/results/auto/s3pol/plans'
for s in seeds:
    f = os.path.join(D, f'{L}_{nm}_{s}.npz')
    if not os.path.exists(f): print(json.dumps(dict(label=L, task=nm, seed=s, missing=True)), flush=True); continue
    us = np.load(f)['us']; t = load_task(nm, s); X = np.asarray(sim_true(t, us)); fin = metric(t, X[-1])
    class _C: pass
    C = _C(); C.task = t; C.seed = s; tf = chain.fine_task(C, 2); Xf = np.asarray(sim_true(tf, np.repeat(us, 2, 0))); ff = metric(t, Xf[-1])
    print(json.dumps(dict(label=L, task=nm, seed=s, final=fin, final_fine=ff, ok=fin < 0.01, robust=bool(fin < 0.01 and ff < 0.01))), flush=True)
