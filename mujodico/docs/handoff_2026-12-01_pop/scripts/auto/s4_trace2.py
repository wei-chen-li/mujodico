"""S4: early-phase contact trace: per 2 steps, distance of every robot collision geom that can touch the tool, and the tool pose.
usage: s4_trace2.py Task:seed controls.npz [t_end_s]"""
import os, sys; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, mujoco
import plan  # noqa
import xfer_tool  # noqa
import tgate_patch, truestep_patch; tgate_patch.enable(0.5e-3, 'true'); truestep_patch.enable()
from simtools import sim_true
from scene import Scene, load_task
nm, _, sd = sys.argv[1].partition(':'); task = load_task(nm, int(sd or 0)); S = Scene(task); m = S.m; d = mujoco.MjData(m)
us = np.load(sys.argv[2])['us']; X = np.asarray(sim_true(task, us)); te = float(sys.argv[3]) if len(sys.argv) > 3 else 1.2
o = S.objects[0]; a = o['qadr']; rg = [g for g in S.robot_geoms if any(S.can(g, e) for e in o['geoms'])]; ft = np.zeros(6)
for t in range(0, int(te / m.opt.timestep), 2):
    d.qpos[:] = X[t, :m.nq]; mujoco.mj_kinematics(m, d)
    mujoco.mj_forward(m, d); cons = sorted({(m.geom(c.geom1).name or str(c.geom1), m.geom(c.geom2).name or str(c.geom2)) for c in d.contact[:d.ncon] if c.dist < 1e-3})
    ds = {m.geom(g).name or str(g): round(1e3 * min(mujoco.mj_geomDistance(m, d, g, e, 0.2, ft) for e in o['geoms']), 1) for g in rg}
    print(f't {t * m.opt.timestep:.2f} tool {np.round(1e3 * X[t, a:a + 3]).astype(int).tolist()} quat {np.round(X[t, a + 3:a + 7], 2).tolist()} dist mm {ds} contacts {cons}', flush=True)
