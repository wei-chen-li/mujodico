"""S2: per-process cold start of the judge (build + first dt and dt/2 rollout). python s2_cold.py Task seed light|sim_true"""
import os, sys, time, json
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import plan  # noqa
import xfer_tool  # noqa
import tgate_patch, truestep_patch; tgate_patch.enable(0.5e-3, 'true'); truestep_patch.enable()
import simtools, batch_xfer as BX, bench_tasks as T
from scene import load_task
nm, seed, mode = sys.argv[1], int(sys.argv[2]), sys.argv[3]
task = load_task(nm, seed); fname = nm + 'F2T'
if fname not in T.TASKS:
    if hasattr(T.TASKS[nm], 'DT'): xfer_tool.fine_alg(nm, 2)
    else:
        import pace_tasks; pace_tasks.fine_tc(nm, 2)
sim = BX.sim_true_light if mode == 'light' else simtools.sim_true
us = np.zeros((task.horizon, task.nu))
t = time.time(); sim(task, us); t1 = time.time() - t
t = time.time(); sim(T.TASKS[fname](seed), np.repeat(us, 2, 0)); t2 = time.time() - t
print('COLD', json.dumps(dict(task=nm, mode=mode, first_dt=round(t1, 1), first_dt2=round(t2, 1))), flush=True)
