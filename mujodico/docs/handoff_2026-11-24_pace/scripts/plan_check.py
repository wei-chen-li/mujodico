"""E0.1 validity guard and grasp detector (HANDOFF_closure.md stage 0).

For a saved plan (npz with `us`), roll out the TRUE law (simtools.sim_true, CPU) and report per object of the
closure spec (free bodies paired with robot geoms in the contact list):
  vmax / wmax     max linear / angular speed (flag > 2 m/s or > 15 rad/s -> invalid, class T7)
  held(k)         two robot geoms within 2 mm of the object whose push normals have dot < -0.5 (MuJoCo C geometry)
  carried         held at every step where the object is > 1 cm above its start height (None: never lifted)
  closure s_o     along the plan (closure.Closure tier A0, ell 1 cm)
  dmin            min robot-object gap over the plan
plus the true metric and a failure class (section 9.1, heuristic: T1 no approach, T2 one-sided, T3 straddle no close,
T4 closed no lift, T5 lifted then lost, T7 invalid).

usage: python plan_check.py <Task> <seed> <plan.npz> [--json]     or import check(task, us)
"""
import os, sys, json
os.environ.setdefault('JAX_PLATFORMS', 'cpu')
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(HERE, '..', '..', 'handoff_2026-11-23_bench', 'scripts'))
import numpy as np
import mujoco
import jax
jax.config.update('jax_enable_x64', True)
import closure as CL

VMAX, WMAX, HELD_D, LIFT_DZ = 2.0, 15.0, 0.002, 0.01
_CL = {}


def _gaps(m, d, rg, og):
  """per robot geom: (gap, push normal on the object) to its nearest object geom (mj_geomDistance)."""
  out = []
  ft = np.zeros(6)
  for g in rg:
    best = (np.inf, np.zeros(3))
    for o in og:
      dist = mujoco.mj_geomDistance(m, d, g, o, 0.05, ft)
      if dist < best[0]:
        v = ft[3:] - ft[:3]   # from the robot geom's nearest point to the object's
        nv = np.linalg.norm(v)
        if nv > 1e-9:
          nrm = v / nv * (1.0 if dist >= 0 else -1.0)
        else:   # touching exactly: use centre-to-centre
          nrm = d.xipos[m.geom_bodyid[o]] - d.geom_xpos[g]; nrm = nrm / (np.linalg.norm(nrm) + 1e-12)
        best = (dist, nrm)
    out.append(best)
  return out


def check(task, us, X=None, ell=0.01):
  from simtools import sim_true, metric
  m = task.model
  if X is None:
    X = sim_true(task, us)
  key = (type(task).__name__,)
  if key not in _CL:
    _CL[key] = CL.Closure(task)
  C = _CL[key]
  C.task = task
  sfun = jax.jit(lambda x: C.scores(x, ell)[0])
  d = mujoco.MjData(m)
  res = dict(true_goal=float(metric(task, X[-1])) if np.isfinite(X).all() else float('inf'), finite=bool(np.isfinite(X).all()),
             objects={})
  N = len(X)
  S = np.array([np.asarray(sfun(jax.numpy.asarray(x))) for x in X]) if res['finite'] else np.full((N, C.nO), np.nan)
  for k_o, o in enumerate(C.O):
    b = o['body']
    jid = [j for j in range(m.njnt) if m.jnt_bodyid[j] == b and m.jnt_type[j] == mujoco.mjtJoint.mjJNT_FREE]
    qa = m.jnt_qposadr[jid[0]]; va = m.nq + m.jnt_dofadr[jid[0]]
    v = X[:, va:va + 3]; w = X[:, va + 3:va + 6]
    vmax = float(np.nanmax(np.linalg.norm(v, axis=1))); wmax = float(np.nanmax(np.linalg.norm(w, axis=1)))
    z0 = X[0, qa + 2]; z = X[:, qa + 2]
    held = []; dmin = np.inf; nopp = []
    for k in range(N):
      if not np.isfinite(X[k]).all():
        held.append(False); nopp.append(0); continue
      d.qpos[:] = X[k, :m.nq]; mujoco.mj_kinematics(m, d)
      gp = _gaps(m, d, o['geoms'], o['obj_geoms'])
      dmin = min(dmin, min(g[0] for g in gp))
      near = [g[1] for g in gp if g[0] < HELD_D]
      opp = any(np.dot(near[i], near[j]) < -0.5 for i in range(len(near)) for j in range(i + 1, len(near)))
      held.append(bool(opp)); nopp.append(len(near))
    held = np.array(held)
    lifted = z > z0 + LIFT_DZ
    carried = None if not lifted.any() else bool(held[lifted].all())
    ent = dict(vmax=round(vmax, 3), wmax=round(wmax, 3), valid=bool(vmax <= VMAX and wmax <= WMAX),
               held_frac=round(float(held.mean()), 3), held_first=int(np.argmax(held)) if held.any() else None,
               lifted_frac=round(float(lifted.mean()), 3), zmax_rel=round(float(np.nanmax(z) - z0), 4), carried=carried,
               dmin=round(float(dmin), 4), s_max=round(float(np.nanmax(S[:, k_o])), 3), s_end=round(float(S[-1, k_o]), 3),
               s_mean=round(float(np.nanmean(S[:, k_o])), 3), held_end=bool(held[-1]))
    # failure class (heuristic)
    if not ent['valid'] or not res['finite']:
      cls = 'T7'
    elif dmin > 0.03:
      cls = 'T1'
    elif not held.any():
      cls = 'T2' if ent['s_max'] < 0.3 else 'T3'
    elif not lifted.any():
      cls = 'T4'
    elif not carried:
      cls = 'T5'
    else:
      cls = 'carried'
    ent['cls'] = cls
    res['objects'][o['name']] = ent
  return res


def main():
  import bench_tasks as T
  name, seed, path = sys.argv[1], int(sys.argv[2]), sys.argv[3]
  t = T.TASKS[name](seed)
  us = np.load(path)['us']
  r = check(t, us)
  r.update(task=name, seed=seed, plan=os.path.basename(path))
  print(json.dumps(r))


if __name__ == '__main__':
  main()
