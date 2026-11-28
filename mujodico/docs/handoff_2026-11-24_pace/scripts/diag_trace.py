"""Step trace of a gripper plan under the TRUE law: cube pose rel. start (z, and lateral along the jaw axis), cube speed,
jaw positions, grip commands (absolute), wrist z command vs actual, per-pad gap (mm) and normal force (N, from the
law's contact impulses / dt), held flag.  usage: diag_trace.py <Task> <seed> <plan.npz> [k0:k1]"""
import os, sys
os.environ.setdefault('JAX_PLATFORMS', 'cpu')
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import numpy as np, mujoco, jax
jax.config.update('jax_enable_x64', True)
import plan_check as PC, closure as CL, bench_tasks as T
from simtools import _TRUE, sim_true
from mujodico.examples.methods import IppasLiftedMultipleShooting
from mujodico.trajopt._src import transcriptions as trx
name, seed, path = sys.argv[1], int(sys.argv[2]), sys.argv[3]
k0, k1 = (int(v) for v in (sys.argv[4] if len(sys.argv) > 4 else '0:999').split(':'))
t = T.TASKS[name](seed); m = t.model; C = CL.Closure(t); o = C.O[0]
us = np.load(path)['us']
sim_true(t, us[:1])   # build the cached true-law model
tm = _TRUE[(type(t).__name__, t.horizon)]
with jax.default_device(jax.devices('cpu')[0]):
  X, CF = tm.rollout(np.asarray(t.x_0), np.asarray(us, float), 0.0)
mm = trx.mjx.put_model(m, impl='jax', contact_approximation=t.contact_approx, contact_smoothing=t.contact_smoothing)
_, cts = trx._extract_contact_indices(mm)
dd = jax.jit(trx.mjx.fwd_position)(mm, trx.mjx.make_data(mm, impl='jax'))
pairs = np.asarray(dd._impl.contact.geom)
rows = []
for g in o['geoms']:
  k = [i for i, (a, b) in enumerate(pairs) if g in (a, b)][0]; c = cts[k]
  rows.append(slice(c.cf_index, c.cf_index + (2 * (c.dim - 1) if c.type == trx._Contact.Type.PYRAMIDAL else 1)))
dt = m.opt.timestep
names = [m.actuator(i).name for i in range(m.nu)]; off = np.asarray(getattr(t, 'u_offset', np.zeros(m.nu)))
ia = {n: names.index(n) for n in ('a_wz', 'a_grip', 'a_grip_r') if n in names}
qa = m.jnt_qposadr[m.joint(o['name']).id]; va = m.nq + m.jnt_dofadr[m.joint(o['name']).id]
jl, jr, wz = (m.jnt_qposadr[m.joint(j).id] for j in ('jl', 'jr', 'wz'))
wrz = m.jnt_qposadr[m.joint('wrz').id]
d = mujoco.MjData(m)
print('k   cube dz   dy(jaw)  |v|   jl/jr(q)      grip cmd l/r    wz cmd/act      gaps(mm)                 normal force (N) per pad   held')
for k in range(max(k0, 0), min(k1, len(us))):
  x = X[k]; d.qpos[:] = x[:m.nq]; mujoco.mj_kinematics(m, d)
  gp = PC._gaps(m, d, o['geoms'], o['obj_geoms'])
  near = [g[1] for g in gp if g[0] < 0.002]
  held = any(np.dot(near[i], near[j]) < -0.5 for i in range(len(near)) for j in range(i + 1, len(near)))
  # lateral displacement along the wrist's jaw axis (y rotated by wrist yaw)
  yaw = x[wrz]; jy = np.array([-np.sin(yaw), np.cos(yaw)])
  dlat = float(jy @ (x[qa:qa + 2] - X[0, qa:qa + 2]))
  fn = [float(np.sum(CF[k, r])) / dt for r in rows]
  u = us[k] + off
  print(f"{k:2d} {x[qa+2]-X[0,qa+2]:+.3f}  {dlat:+.3f}  {np.linalg.norm(x[va:va+3]):.2f}  {x[jl]:.3f}/{x[jr]:.3f}  "
        f"{u[ia['a_grip']]:.3f}/{u[ia.get('a_grip_r', ia['a_grip'])]:.3f}   {u[ia['a_wz']]:.3f}/{x[wz]:.3f}   "
        + ' '.join(f"{g[0]*1e3:5.1f}" for g in gp) + '   ' + ' '.join(f"{f:6.1f}" for f in fn) + ('   HELD' if held else ''))
