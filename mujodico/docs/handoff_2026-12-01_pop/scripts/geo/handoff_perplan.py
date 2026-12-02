"""Per-plan hand-off comparison (no selection effect): every plan of every seed through xfer_grip and KSEED, rolled at dt
and at dt/2 (honest law). Rows: seed, plan, handoff, ok_dt, ok_dt2.
  python handoff_perplan.py --task GripperCubeLift --plans 'results/geo/rnd_auto_Y_s{seed}_plans.npz' --seeds 40,44 --out x.jsonl"""
import os, sys, json, argparse
os.environ.setdefault('JAX_PLATFORMS', 'cpu'); os.environ['IPPAS_EXPORT'] = ''
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path[:0] = [HERE, os.path.dirname(HERE)]
import kseed as K   # sets the doc paths
import numpy as np
ap = argparse.ArgumentParser(); ap.add_argument('--task', default='GripperCubeLift'); ap.add_argument('--plans', required=True)
ap.add_argument('--seeds', required=True); ap.add_argument('--out', required=True); ap.add_argument('--lim', type=float, default=0.003)
a = ap.parse_args()
import tgate_patch, truestep_patch; tgate_patch.enable(0.5e-3, 'true'); truestep_patch.enable()
import bench_tasks as T, pace_tasks, xfer_grip as XG
from simtools import sim_true, metric
fname = a.task + 'F2T'
if fname not in T.TASKS: pace_tasks.fine_tc(a.task, 2)
for s in map(int, a.seeds.split(',')):
    z = np.load(a.plans.format(seed=s)); t = T.TASKS[a.task](s); tf = T.TASKS[fname](s); rows = []
    for i in range(len(z['X'])):
        for name in ('xfer', 'kseed'):
            if name == 'xfer': us, _ = XG.build_us(t, z['X'][i], z['U'][i], t.model.opt.timestep, t.horizon)
            else: us, _ = K.build_us(t, z['X'][i], z['U'][i], lim=a.lim)
            m1 = metric(t, np.asarray(sim_true(t, us))[-1]); m2 = metric(t, np.asarray(sim_true(tf, np.repeat(us, 2, 0)))[::2][-1])
            rows.append(dict(seed=s, plan=i, handoff=name, ok_dt=bool(m1 < 0.01), ok_dt2=bool(m2 < 0.01), m1=float(m1), m2=float(m2)))
    with open(a.out, 'a') as fh:
        for r in rows: fh.write(json.dumps(r) + '\n')
    print(s, 'done', flush=True)
