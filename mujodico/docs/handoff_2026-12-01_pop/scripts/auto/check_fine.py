"""honest judge at dt and dt/2 for saved controls. usage: check_fine.py TASK file.npz [...]  (seed parsed from _<seed>.npz)"""
import os, sys, json; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import plan  # noqa (paths)
import xfer_tool  # noqa
import tgate_patch, truestep_patch; tgate_patch.enable(0.5e-3, 'true'); truestep_patch.enable()
from simtools import sim_true, metric
import bench_tasks as T
nm = sys.argv[1]
from scene import load_task; load_task(nm, 0)
fname = nm + 'F2T'
if fname not in T.TASKS:
    if hasattr(T.TASKS[nm], 'DT'): xfer_tool.fine_alg(nm, 2)          # Allegro (DT / T_SEC) tasks
    else:
        import pace_tasks; pace_tasks.fine_tc(nm, 2)                # gripper / other tasks (as kseed --select robust)
for f in sys.argv[2:]:
    seed = int(f.rsplit('_', 1)[1].split('.')[0]); us = np.load(f)['us']; task = T.TASKS[nm](seed)
    X = np.asarray(sim_true(task, us)); fin = float(metric(task, X[-1]))
    Xf = np.asarray(sim_true(T.TASKS[fname](seed), np.repeat(us, 2, 0)))[::2]; ff = float(metric(task, Xf[-1]))
    print('FINE', json.dumps(dict(task=nm, seed=seed, file=os.path.basename(f), final=fin, final_dt2=ff, solved=fin < 0.01, robust=fin < 0.01 and ff < 0.01)), flush=True)
