"""oracle contact schedule from solved controls: honest rollout, per pad slot the fraction of each knot interval in contact
(signed distance to the object <= 0.5 mm); on = fraction >= 0.5. Same npz format as gen_sched.py.
  python oracle_sched.py GripperCubeLift:40 <controls.npz> [<controls.npz> ...]"""
import os, sys, json
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, mujoco, plan as PL
import xfer_tool  # noqa
import tgate_patch, truestep_patch; tgate_patch.enable(0.5e-3, 'true'); truestep_patch.enable()
from simtools import sim_true, metric
from scene import Scene, load_task
nm, _, sd = sys.argv[1].partition(':'); seed = int(sd); N = 15
S = Scene(load_task(nm, seed)); m = S.m; o = S.objects[0]; slots = o['slots']; T = S.task.horizon * m.opt.timestep
for f in sys.argv[2:]:
    us = np.load(f)['us']; Xs = np.asarray(sim_true(S.task, us)); fin = float(metric(S.task, Xs[-1])); d = mujoco.MjData(m)
    con = np.zeros((len(Xs), len(slots)), bool); ft = np.zeros(6)
    for k in range(len(Xs)):
        d.qpos[:] = Xs[k, :m.nq]; mujoco.mj_kinematics(m, d)
        for i, g in enumerate(slots): con[k, i] = min(mujoco.mj_geomDistance(m, d, g, e, 0.05, ft) for e in o['geoms']) <= 5e-4
    t = np.arange(len(Xs)) * m.opt.timestep; kn = np.minimum((t / (T / N)).astype(int), N - 1)
    frac = np.array([[con[kn == k, i].mean() if (kn == k).any() else 0 for i in range(len(slots))] for k in range(N)]); on = (frac >= 0.5).astype(float)
    name = os.path.basename(f).replace('.npz', '')
    print(json.dumps(dict(file=name, final=round(fin, 4), solved=fin < 0.01, first_contact_s={m.geom(g).name: (float(t[np.argmax(con[:, i])]) if con[:, i].any() else None) for i, g in enumerate(slots)},
                          on=[[int(v) for v in row] for row in on])), flush=True)
    if fin < 0.01:
        a = o['qadr']; pts = np.zeros((len(slots), 3)); nrm = np.zeros((len(slots), 3))
        for i, g in enumerate(slots):
            ks = np.nonzero(con[:, i])[0]
            if not len(ks): continue
            kk = ks[len(ks) // 2]; d.qpos[:] = Xs[kk, :m.nq]; mujoco.mj_kinematics(m, d)
            from scipy.spatial.transform import Rotation as Rr
            R = Rr.from_quat(np.roll(Xs[kk, a + 3:a + 7], -1)).as_matrix(); P_ = Xs[kk, a:a + 3]
            dist = [mujoco.mj_geomDistance(m, d, g, e, 0.05, ft) for e in o['geoms']]; e = o['geoms'][int(np.argmin(dist))]
            mujoco.mj_geomDistance(m, d, g, e, 0.05, ft); po = ft[3:].copy(); c = slot_core_c = d.geom_xpos[g].copy()
            n = c - po; n /= np.linalg.norm(n) + 1e-12; pts[i] = R.T @ (po - P_); nrm[i] = R.T @ n
        np.savez(os.path.join(PL.RES_DIR, f'oracle_{nm}_{seed}_{name}.npz'), slots=np.array(slots), obj_geoms=np.array(o['geoms']), tk=np.arange(N) * T / N, on=on, pts=pts, nrm=nrm)
