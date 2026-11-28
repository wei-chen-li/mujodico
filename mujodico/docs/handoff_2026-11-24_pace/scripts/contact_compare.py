"""Contact development on two objects that look the same to the pads (2026-11-25):
  capsule CJK (true capsule, narrow feet) vs rounded tall box TBRk (box 5x5x8 rounded at g 1 = the same capsule shape for
  the pads; box-face table support; judged by the rounded law).
Each plan is rolled out under the law it was judged by.  Pad distance = distance of the pad centre to the capsule axis
segment (half-length 1.5 cm) minus 2.5 cm minus the pad radius, identical for both objects.
Per run: first touch (step, pad height rel. centre, push-normal z), one-sided phase until the first straddle (steps,
object xy shift / shift toward the far side / tilt / yaw during it), contact losses before the straddle, straddle step,
outcome class, final metric (checked against the stored row).
usage: contact_compare.py <plan_dir> <out.jsonl>"""
import os, sys, json
os.environ.setdefault('JAX_PLATFORMS', 'cpu'); os.environ['IPPAS_EXPORT'] = ''
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, '..', '..', 'handoff_2026-11-23_bench', 'scripts'))
import numpy as np, jax, mujoco
jax.config.update('jax_enable_x64', True)
import bench_tasks as T, round_patch as RP
from simtools import metric
from mujodico.mjx._src import collision_driver as CD
from mujodico.mjx._src.types import GeomType
from mujodico.examples.methods import IppasLiftedMultipleShooting
K = (GeomType.SPHERE, GeomType.BOX); ORIG = CD._COLLISION_FUNC[K]
D, OUT = sys.argv[1], sys.argv[2]
PR, RAD, HL = 0.006, 0.025, 0.015
ARMS = [('CJK', 'GripperCapsuleLift', 0.0), ('TBRk', 'GripperTallBoxLift', 1.0)]


def roll(task, us, gj):
  CD._COLLISION_FUNC[K] = ORIG if gj <= 0 else RP.make_collider(ORIG, dict(g=0.0, gj=gj, scope='robot', mode='in'))
  X = np.asarray(IppasLiftedMultipleShooting(task).rollout(task.x_0, us, 0.0)[0])
  CD._COLLISION_FUNC[K] = ORIG
  return X


def tilt(q):
  w, x, y, z = q; return float(np.degrees(np.arccos(np.clip(1 - 2 * (x * x + y * y), -1, 1))))


def yaw(q):
  w, x, y, z = q; return float(np.arctan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z)))


rows = {}
for f, lab in (('../results/closure/rows_snap.jsonl', 'CJK'), ('../results/mh/rows_w9.jsonl', 'TBRk')):
  for l in open(os.path.join(HERE, f)):
    r = json.loads(l)
    if r['label'] == lab: rows[(lab, r['seed'])] = r
for lab, name, gj in ARMS:
  for s in range(20):
    p = os.path.join(D, f'{lab}_{name}_{s}.npz')
    if not os.path.exists(p): continue
    t = T.TASKS[name](s); m = t.model; us = np.load(p)['us']
    X = roll(t, us, gj); r = metric(t, X[-1])
    qa = m.jnt_qposadr[m.joint('cubeA').id]; d = mujoco.MjData(m)
    pads = [m.geom(n).id for n in ('pad0', 'pad1', 'padr0', 'padr1')]
    gaps, norms, zrel = [], [], []
    for k in range(len(X)):
      d.qpos[:] = X[k, :m.nq]; mujoco.mj_kinematics(m, d)
      R = d.xmat[m.body('cubeA').id].reshape(3, 3); c = d.xpos[m.body('cubeA').id]
      g_, n_, z_ = [], [], []
      for i in pads:
        pl = R.T @ (d.geom_xpos[i] - c); a = np.array([0, 0, np.clip(pl[2], -HL, HL)]); v = pl - a
        dist = np.linalg.norm(v) - RAD - PR; nl = v / (np.linalg.norm(v) + 1e-12)
        g_.append(dist); n_.append(R @ nl); z_.append(pl[2])
      gaps.append(g_); norms.append(n_); zrel.append(z_)
    gaps = np.array(gaps); norms = np.array(norms); zrel = np.array(zrel)
    touch = gaps < 0.001
    left = touch[:, :2].any(1); right = touch[:, 2:].any(1)
    strad = left & right
    anyt = left | right
    kt = int(np.argmax(anyt)) if anyt.any() else None
    ks = int(np.argmax(strad)) if strad.any() else None
    row = dict(label=lab, seed=s, metric=round(r, 4), row_metric=round(rows[(lab, s)]['true_goal'], 4) if (lab, s) in rows else None,
               solved=bool(r < 0.01), k_touch=kt, k_straddle=ks)
    if kt is not None:
      i0 = int(np.argmax(touch[kt]))
      row.update(touch_z_mm=round(float(zrel[kt, i0]) * 1e3, 1), touch_nz=round(float(norms[kt, i0, 2]), 2),
                 first_side='L' if i0 < 2 else 'R')
      k1 = ks if ks is not None else len(X) - 1
      seg = slice(kt, k1 + 1)
      # direction from the touching side toward the far side (world xy): minus the push normal (normal points object->pad)
      ndir = -norms[kt, i0, :2]; ndir /= (np.linalg.norm(ndir) + 1e-12)
      dxy = X[k1, qa:qa + 2] - X[kt, qa:qa + 2]
      row.update(one_sided_steps=int(k1 - kt), shift_mm=round(float(np.linalg.norm(dxy)) * 1e3, 1),
                 shift_far_mm=round(float(dxy @ ndir) * 1e3, 1),
                 tilt_one_sided=round(max(tilt(x[qa + 3:qa + 7]) for x in X[seg]), 1),
                 yaw_one_sided=round(float(np.degrees(abs(yaw(X[k1, qa + 3:qa + 7]) - yaw(X[kt, qa + 3:qa + 7])))), 1),
                 losses=int(np.sum(anyt[kt:k1][:-1] & ~anyt[kt:k1][1:])) if k1 > kt else 0)
    if ks is not None:
      jaw = [m.jnt_qposadr[m.joint(j).id] for j in ('jl', 'jr')]
      row.update(jaw_at_straddle=[round(float(X[ks, j]), 3) for j in jaw], straddle_z_mm=round(float(zrel[ks].mean()) * 1e3, 1),
                 held_frac=round(float(strad[ks:].mean()), 2), max_tilt_after=round(max(tilt(x[qa + 3:qa + 7]) for x in X[ks:]), 1))
    row['cls'] = 'solved' if r < 0.01 else ('A' if kt is None else ('B one-sided' if ks is None else 'straddled, lost'))
    print(json.dumps(row), flush=True)
    with open(OUT, 'a') as fh: fh.write(json.dumps(row) + '\n')
