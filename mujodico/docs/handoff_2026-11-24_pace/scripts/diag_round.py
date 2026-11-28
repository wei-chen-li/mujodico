"""Hand-off failure classes of rounding phase-1 plans (HANDOFF_model_homotopy.md 4.7).
For each plan: rollout under the ROUNDED true law (blur g, the model it was planned in) and under the SHARP true law.
Features
  round_metric / sharp_metric     direct transfer
  pen_true_mm    min signed distance (mm) of a pad sphere to the TRUE cube box along the rounded trajectory before its
                 first opposed (held) step: < -1 mm = the plan passes where the true corner/edge is
  jaw_misalign   yaw angle (deg) between the jaw axis and the nearest cube face normal at the rounded plan's first held step
  first_touch    sharp rollout: 'top' if the first pad contact (gap < 1 mm) has a vertical push normal or lies within 3 mm
                 of the top face, else 'side'
  slip_mm / rot_deg  sharp rollout: cube motion relative to the wrist while held (max over held steps)
  held_round / held_sharp  steps with opposed pads within 2 mm
Classes: ok (sharp solves); H1 corner strike (pen_true < -1 mm or misalign > 20 deg); H2 top strike (first_touch top and
the sharp plan never holds); H3 loose/shifted grip (held in sharp but slip > 1 cm or rot > 10 deg); other.
usage: diag_round.py <plan_dir> <label,...> <a:b> <g> <out.jsonl> [Task]"""
import os, sys, json
os.environ.setdefault('JAX_PLATFORMS', 'cpu')
os.environ['IPPAS_EXPORT'] = ''
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, '..', '..', 'handoff_2026-11-23_bench', 'scripts'))
import numpy as np, mujoco, jax
jax.config.update('jax_enable_x64', True)
import bench_tasks as T, closure as CL, plan_check as PC, round_patch as RP
from simtools import metric
from mujodico.mjx._src import collision_driver as CD
from mujodico.mjx._src.types import GeomType
from mujodico.examples.methods import IppasLiftedMultipleShooting

D, labs, rng, g, OUT = sys.argv[1], sys.argv[2].split(','), sys.argv[3], float(sys.argv[4]), sys.argv[5]
TASK = sys.argv[6] if len(sys.argv) > 6 else 'GripperCubeLift'
a, b = (int(v) for v in rng.split(':'))
K = (GeomType.SPHERE, GeomType.BOX); ORIG = CD._COLLISION_FUNC[K]
ROUNDED = RP.make_collider(ORIG, dict(g=0.0, gj=g, scope='robot', mode='in'))


def roll(task, us, rounded):
  CD._COLLISION_FUNC[K] = ROUNDED if rounded else ORIG
  tm = IppasLiftedMultipleShooting(task)
  X = tm.rollout(task.x_0, us, 0.0)[0]
  CD._COLLISION_FUNC[K] = ORIG
  return X


def held_steps(m, X, o):
  d = mujoco.MjData(m); out = []; first_touch = None
  for k in range(len(X)):
    d.qpos[:] = X[k, :m.nq]; mujoco.mj_kinematics(m, d)
    gp = PC._gaps(m, d, o['geoms'], o['obj_geoms'])
    n2 = [gg for gg in gp if gg[0] < 0.002]
    out.append(any(np.dot(n2[i][1], n2[j][1]) < -0.5 for i in range(len(n2)) for j in range(i + 1, len(n2))))
    t1 = [gg for gg in gp if gg[0] < 0.001]
    if t1 and first_touch is None:
      first_touch = (k, t1)
  return np.array(out), first_touch, gp


for lab in labs:
  for s in range(a, b):
    p = os.path.join(D, f'{lab}_{TASK}_{s}.npz')
    if not os.path.exists(p): continue
    t = T.TASKS[TASK](s); m = t.model; us = np.load(p)['us']; o = CL.Closure(t).O[0]
    qa = m.jnt_qposadr[m.joint('cubeA').id]; w = m.jnt_qposadr[m.joint('wx').id]
    cube = m.geom('cubeA').id; h = m.geom_size[cube]
    Xr = roll(t, us, True); Xs = roll(t, us, False)
    rm, sm = metric(t, Xr[-1]), metric(t, Xs[-1])
    Hr, _, _ = held_steps(m, Xr, o); Hs, ft, _ = held_steps(m, Xs, o)
    # pad penetration of the TRUE box along the rounded trajectory before its first held step
    d = mujoco.MjData(m); kh = int(np.argmax(Hr)) if Hr.any() else len(Xr) - 1
    pen = np.inf; mis = None
    pads = [m.geom(n).id for n in o['geoms']]
    for k in range(kh + 1):
      d.qpos[:] = Xr[k, :m.nq]; mujoco.mj_kinematics(m, d)
      R = d.geom_xmat[cube].reshape(3, 3); c = d.geom_xpos[cube]
      for gid in pads:
        pl = R.T @ (d.geom_xpos[gid] - c); q = np.clip(pl, -h, h)
        out = np.linalg.norm(pl - q); inside = -np.min(h - np.abs(pl)) if out == 0 else out
        pen = min(pen, inside - m.geom_size[gid, 0])
    if Hr.any():
      d.qpos[:] = Xr[kh, :m.nq]; mujoco.mj_kinematics(m, d)
      jl, jr = d.geom_xpos[pads[0]], d.geom_xpos[pads[-1]]; ax = (jr - jl)[:2]; ax /= np.linalg.norm(ax) + 1e-12
      R = d.geom_xmat[cube].reshape(3, 3); fx = R[:2, 0] / (np.linalg.norm(R[:2, 0]) + 1e-12)
      ang = np.degrees(np.arccos(np.clip(abs(ax @ fx), 0, 1))); mis = float(min(ang, 90 - ang))
    ftop = None
    if ft is not None:
      k, gl = ft; d.qpos[:] = Xs[k, :m.nq]; mujoco.mj_kinematics(m, d)
      ftop = 'top' if any(abs(gg[1][2]) > 0.7 for gg in gl) else 'side'
    slip = rot = 0.0
    if Hs.any():
      ks = np.where(Hs)[0]; k0 = ks[0]
      rel0 = Xs[k0, qa:qa + 3] - Xs[k0, w:w + 3]
      for k in ks:
        slip = max(slip, float(np.linalg.norm((Xs[k, qa:qa + 3] - Xs[k, w:w + 3]) - rel0)))
        q0, q1 = Xs[k0, qa + 3:qa + 7], Xs[k, qa + 3:qa + 7]
        rot = max(rot, float(2 * np.degrees(np.arccos(min(1.0, abs(float(q0 @ q1)))))))
    if sm < 0.01: cls = 'ok'
    elif pen < -0.001 or (mis is not None and mis > 20): cls = 'H1'
    elif ftop == 'top' and not Hs.any(): cls = 'H2'
    elif Hs.any() and (slip > 0.01 or rot > 10): cls = 'H3'
    else: cls = 'other'
    row = dict(lab=lab, seed=s, g=g, round_metric=round(rm, 4), sharp_metric=round(sm, 4), cls=cls, pen_true_mm=round(pen * 1e3, 2),
               jaw_misalign=None if mis is None else round(mis, 1), first_touch=ftop, held_round=int(Hr.sum()), held_sharp=int(Hs.sum()),
               slip_mm=round(slip * 1e3, 1), rot_deg=round(rot, 1))
    print(json.dumps(row), flush=True)
    with open(OUT, 'a') as fh: fh.write(json.dumps(row) + '\n')
