"""Why are GripperCubeLift P2 solves fragile at dt/2? Roll stored P2 controls at dt and dt/2 (honest law)."""
import os, sys
os.environ.setdefault('JAX_PLATFORMS', 'cpu'); os.environ['IPPAS_EXPORT'] = ''
H = 'mujodico/docs'
for dd in ('handoff_2026-11-23_bench/scripts', 'handoff_2026-11-24_pace/scripts', 'handoff_2026-11-22/scripts', 'handoff_2026-11-14/followup/scripts',
           'handoff_2026-11-25_mech/scripts', 'handoff_2026-11-27_diag/scripts', 'handoff_2026-11-28_fixes/scripts', 'handoff_2026-11-28_r3/scripts',
           'handoff_2026-11-29_local/scripts', 'handoff_2026-11-29_pace/scripts', 'handoff_2026-11-29_tools/scripts', 'handoff_2026-11-30_liftstack/scripts'):
    sys.path.insert(0, os.path.join(H, dd))
import numpy as np
import tgate_patch, truestep_patch
tgate_patch.enable(0.5e-3, 'true'); truestep_patch.enable()
import bench_tasks as T, pace_tasks
from simtools import sim_true, metric
lab, task, seeds = sys.argv[1], sys.argv[2], [int(s) for s in sys.argv[3].split(',')]
D = 'mujodico/docs/handoff_2026-12-01_pop/results/pol/plans'
fname = task + 'F2T'
if fname not in T.TASKS: pace_tasks.fine_tc(task, 2)
yaw = lambda q: 2 * np.arctan2(q[3], q[0])
for s in seeds:
    us = np.load(f'{D}/{lab}_{task}_{s}.npz')['us']; t = T.TASKS[task](s); tf = T.TASKS[fname](s); m = t.model
    a = T._qpos_adr(m, 'cubeA'); w = T._qpos_adr(m, 'wx'); jl = T._qpos_adr(m, 'jl'); jr = T._qpos_adr(m, 'jr')
    Xc = np.asarray(sim_true(t, us)); Xf = np.asarray(sim_true(tf, np.repeat(us, 2, 0)))[::2]
    print(f'seed {s}: cube yaw0 {yaw(t.x_0[a+3:a+7]):+.3f}')
    for k in range(0, 51, 5):
        row = []
        for X in (Xc, Xf):
            x = X[k]; row.append(f'cz {x[a+2]:.3f} cyaw {yaw(x[a+3:a+7]):+.3f} wyaw {x[w+5]:+.3f} wz {x[w+2]:.3f} jaws {x[jl]:.4f}/{x[jr]:.4f}')
        print(f'  k{k:2d} dt: {row[0]} || dt/2: {row[1]}')
