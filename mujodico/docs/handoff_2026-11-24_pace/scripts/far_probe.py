"""Far-field response probe (2026-11-25): what does the PLANNING model's smoothed contact law do to the object while the
pads are still approaching?  capsule (GripperCapsuleLift) vs rounded tall box (GripperTallBoxLift + round_patch g 1,
the same capsule shape for the pads, box support) vs the sharp cube (reference).
Robot at rest with hold controls; object at rest on the table.  Poses:
  sym  : both pads at gap delta from the object's side at mid-height (pad inner surface at q = r + delta)
  high : one pad at gap delta from the side, 20 mm above the object's centre; the other pad 15 mm off the other side
One planning step (planning transcription's true_step at smoothing mult x base) and its Jacobian w.r.t. the controls.
Reported (baseline with the pads 10 cm away subtracted): object linear speed after the step (mm/s), angular speed (deg/s),
||d v_obj / d u|| and ||d w_obj / d u|| (per unit control), split into wrist (6) and jaws (2).
usage: far_probe.py <out.jsonl>"""
import os, sys, json
os.environ.setdefault('JAX_PLATFORMS', 'cpu'); os.environ['IPPAS_EXPORT'] = ''
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, '..', '..', 'handoff_2026-11-23_bench', 'scripts'))
sys.path.insert(0, os.path.join(HERE, '..', '..', 'handoff_2026-11-22', 'scripts'))
import numpy as np, jax, jax.numpy as jp
jax.config.update('jax_enable_x64', True)
import bench_tasks as T, round_patch as RP
SUF = ''
if float(os.environ.get('PLAN_INERTIA', '1') or 1) != 1.0 or os.environ.get('PLAN_MODEL'):
  import support_patch; support_patch.apply()
  SUF = f" [inertia x{os.environ.get('PLAN_INERTIA', '1')}{', ' + os.environ['PLAN_MODEL'] if os.environ.get('PLAN_MODEL') else ''}]"
from reloc_lms import LMS_KW
from mujodico.mjx._src import collision_driver as CD
from mujodico.mjx._src.types import GeomType
from mujodico.examples.methods import IppasLiftedMultipleShooting
K = (GeomType.SPHERE, GeomType.BOX); ORIG = CD._COLLISION_FUNC[K]
OUT = sys.argv[1]
PR = 0.006
OBJ_ALL = [('capsule wide feet', 'GripperCapsuleLiftWide', 0.0, 0.025, 0.04), ('capsule', 'GripperCapsuleLift', 0.0, 0.025, 0.04), ('rounded tall box', 'GripperTallBoxLift', 1.0, 0.025, 0.04),
       ('cube (sharp)', 'GripperCubeLift', 0.0, 0.025, 0.025)]
OBJ = [o for o in OBJ_ALL if not os.environ.get('FAR_ONLY') or o[0] in os.environ['FAR_ONLY'].split(',')]


def adr(m, j): return int(m.jnt_qposadr[m.joint(j).id])


for tag, name, g, rad, zc in OBJ:
  CD._COLLISION_FUNC[K] = ORIG if g <= 0 else RP.make_collider(ORIG, dict(g=g, gj=0.0, scope='robot', mode='in'))
  for s in (0, 1, 2):
    t = T.TASKS[name](s); m = t.model; nq = m.nq
    lms = IppasLiftedMultipleShooting(t, **LMS_KW); tr = lms.transcription
    a = adr(m, 'cubeA'); w = adr(m, 'wx'); jl, jr = adr(m, 'jl'), adr(m, 'jr')
    va = nq + int(m.jnt_dofadr[m.joint('cubeA').id])
    pa = t.x_0[a:a + 3].copy(); q0 = t.x_0[a + 3:a + 7]
    ya = 0.0 if 'apsule' in name else float(2 * np.arctan2(q0[3], q0[0]))
    ey = np.array([-np.sin(ya), np.cos(ya)])
    off = np.asarray(t.u_offset)
    def state(dl, dr, dz, lateral=0.0):
      x = np.array(t.x_0, float)
      x[w:w + 2] = pa[:2] + lateral * ey; x[w + 2] = zc + 0.035 + dz; x[w + 5] = ya
      x[jl] = rad + dl; x[jr] = rad + dr
      u = np.concatenate([x[w:w + 6], [x[jl], x[jr]]]) - off
      return x, u
    def step_fn(mult):
      eps = jp.asarray(tr.contact_smoothing * mult)
      def f(x, u):
        xn = tr.true_step(x, u, eps)[0]
        return jp.concatenate([xn[va:va + 3], xn[va + 3:va + 6]])
      return jax.jit(f), jax.jit(jax.jacfwd(f, argnums=1))
    for mult in (1.0, 0.1, 0.01):
      f, J = step_fn(mult)
      xb, ub = state(0.04 - rad, 0.04 - rad, 0.10)          # baseline: pads 10 cm above
      b = np.asarray(f(jp.asarray(xb), jp.asarray(ub))); Jb = np.asarray(J(jp.asarray(xb), jp.asarray(ub)))
      poses = [('sym', dl, (dl, dl, 0.0, 0.0)) for dl in (0.0, 0.002, 0.005, 0.010, 0.020)] + \
              [('high', dl, (dl, 0.015, 0.020, 0.0)) for dl in (0.0, 0.002, 0.005, 0.010)]
      for kind, dl, (l_, r_, dz, lat) in poses:
        x, u = state(l_, r_, dz, lat)
        v = np.asarray(f(jp.asarray(x), jp.asarray(u))) - b; Jx = np.asarray(J(jp.asarray(x), jp.asarray(u))) - Jb
        row = dict(obj=tag + SUF, seed=s, mult=mult, pose=kind, gap_mm=dl * 1e3,
                   v_mm_s=round(float(np.linalg.norm(v[:3])) * 1e3, 3), w_deg_s=round(float(np.degrees(np.linalg.norm(v[3:]))), 3),
                   dv_du_wrist=round(float(np.linalg.norm(Jx[:3, :6])), 4), dv_du_jaw=round(float(np.linalg.norm(Jx[:3, 6:])), 4),
                   dw_du_wrist=round(float(np.linalg.norm(Jx[3:, :6])), 4), dw_du_jaw=round(float(np.linalg.norm(Jx[3:, 6:])), 4))
        print(json.dumps(row), flush=True)
        with open(OUT, 'a') as fh: fh.write(json.dumps(row) + '\n')
  CD._COLLISION_FUNC[K] = ORIG
