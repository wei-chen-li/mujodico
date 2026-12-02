"""Replay saved controls under the honest law and print object poses + robot-object distances over time.
usage: trace_us.py TASK SEED file.npz [every]"""
import os, sys; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, mujoco
import plan  # noqa (paths)
import xfer_tool  # noqa
import tgate_patch, truestep_patch; tgate_patch.enable(0.5e-3, 'true'); truestep_patch.enable()
from simtools import sim_true, metric
from scene import Scene, load_task
nm, seed, f = sys.argv[1], int(sys.argv[2]), sys.argv[3]; ev = int(sys.argv[4]) if len(sys.argv) > 4 else 3
S = Scene(load_task(nm, seed)); m = S.m; d = mujoco.MjData(m); us = np.load(f)['us']
X = np.asarray(sim_true(S.task, us)); dt = m.opt.timestep; ft = np.zeros(6)
rg = [g for g in range(m.ngeom) if m.geom_bodyid[g] in S.robot and any(S.can(g, e) for o in S.objects for e in o['geoms'])]
print('objects', [(o['name'], o['moving']) for o in S.objects], 'final metric', float(metric(S.task, X[-1])), 'goal', [np.round(o['goal'][:3], 3).tolist() for o in S.objects])
for k in range(0, len(X), ev):
    d.qpos[:] = X[k, :m.nq]; mujoco.mj_forward(m, d)
    line = f't {k * dt:5.2f}'
    for o in S.objects:
        a = o['qadr']; line += f" | {o['name']} {np.round(X[k, a:a + 3], 3).tolist()}"
        dist = [round(1e3 * min(mujoco.mj_geomDistance(m, d, g, e, 0.2, ft) for e in o['geoms']), 1) for g in rg]
        line += f' robot-mm {dist}'
    con = sorted({(m.body(m.geom_bodyid[d.contact[c].geom1]).name, m.body(m.geom_bodyid[d.contact[c].geom2]).name) for c in range(d.ncon)})
    print(line, '| contacts', con, flush=True)
