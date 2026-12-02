"""E0-b part 1: sweep-force unit test (HV1).  Run from mujodico-main-dev/ after `source pace_env.sh`.

GripperCubeLiftGrasped seed 0 (wrist at grasp height, aligned with the cube faces, cube at rest on the table).
Left pad at gap g from the cube's side face, right pad 15 mm away; wrist moving purely tangentially (up, +z) at v;
servo target chosen so the wrist servo holds v (target = z + kv/kp * v).  ONE true-law step (MJX Hunt-Crossley SAP,
smoothing 0, far-field margin -1 = the judge's law), stepped directly with mjx.step (checked against simtools.sim_true).

Arms: base | sub4 (same 0.05 s as 4 substeps, refsafe tc follows dt as in step_iso) | sub4T (4 substeps, tc floored at the
base 2 dt = same contact model) | tgate (local patch, margin 0.5 mm) | ellip (opt.cone = elliptic).
Per case: pad-cube force on the cube (world N, time-averaged over the step), its share of the cube weight, cube dv (mm/s),
cube dz (um), wrist vz after the step.  Controls: gap 20 mm (far) and v = 0.
usage: sweep_test.py [arms comma] [out.txt]
"""
import os, sys, time
H = 'mujodico/docs'
for dd in ('handoff_2026-11-23_bench/scripts', 'handoff_2026-11-24_pace/scripts', 'handoff_2026-11-22/scripts',
           'handoff_2026-11-14/followup/scripts', 'handoff_2026-11-25_mech/scripts', 'handoff_2026-11-27_diag/scripts',
           'handoff_2026-11-28_fixes/scripts', 'handoff_2026-11-28_r3/scripts', 'handoff_2026-11-29_local/scripts',
           'handoff_2026-11-29_pace/scripts', 'handoff_2026-11-30_liftstack/scripts'):
  sys.path.insert(0, os.path.join(H, dd))
os.environ.setdefault('JAX_PLATFORMS', 'cpu')
import numpy as np, mujoco, jax, jax.numpy as jp
jax.config.update('jax_enable_x64', True)
import bench_tasks as T
from mujodico import mjx
import tgate_patch

ARMS = (sys.argv[1] if len(sys.argv) > 1 else 'base,sub4,sub4T,tgate,ellip').split(',')
OUT = sys.argv[2] if len(sys.argv) > 2 else None
TASK = 'GripperCubeLiftGrasped'
GAPS = (-0.1e-3, 0.5e-3, 1e-3, 2e-3, 20e-3)
VS = (0.0, 0.05, 0.2, 0.6)
lines = []
def say(s=''):
  print(s, flush=True); lines.append(s)

t0 = T.TASKS[TASK](0); m0 = t0.model; DT = float(m0.opt.timestep)
off = np.asarray(getattr(t0, 'u_offset', np.zeros(m0.nu)), float)
A = T._qpos_adr(m0, 'cubeA'); VA = m0.nq + int(m0.jnt_dofadr[m0.joint('cubeA').id])
W = T._qpos_adr(m0, 'wx'); WZ = T._qpos_adr(m0, 'wz'); VWZ = m0.nq + int(m0.jnt_dofadr[m0.joint('wz').id])
JL, JR = T._qpos_adr(m0, 'jl'), T._qpos_adr(m0, 'jr')
gid = lambda m, n: m.geom(n).id
CUBE = gid(m0, 'cubeA'); PADS = {gid(m0, n) for n in ('pad0', 'pad1', 'padr0', 'padr1')}
mass = float(m0.body_subtreemass[m0.body('cubeA').id]); WEIGHT = mass * 9.81
iz = [i for i in range(m0.nu) if m0.actuator(i).trnid[0] == m0.joint('wz').id][0]
kp, kv = -float(m0.actuator_biasprm[iz, 1]), -float(m0.actuator_biasprm[iz, 2])
ijl = [i for i in range(m0.nu) if m0.actuator(i).trnid[0] == m0.joint('jl').id][0]
ijr = [i for i in range(m0.nu) if m0.actuator(i).trnid[0] == m0.joint('jr').id][0]


def state_ctrl(gap, v):
  x = np.array(t0.x_0, float)
  x[m0.nq:] = 0.0
  x[JL] = T.CUBE_H + gap; x[JR] = T.CUBE_H + 0.015
  x[VWZ] = v
  u = np.array(t0.u_ref, float) + off                      # absolute targets
  u[:6] = x[W:W + 6]; u[iz] = x[WZ] + kv / kp * v
  u[ijl] = x[JL]; u[ijr] = x[JR]
  return x, u


def make(arm):
  """returns (step_fn(x, u) -> (x_next, force_on_cube_avg, pad-cube rows info), nsub)"""
  tgate_patch.disable()
  m = T.TASKS[TASK](0).model
  nsub = 1
  if arm == 'ellip':
    m.opt.cone = mujoco.mjtCone.mjCONE_ELLIPTIC
  if arm in ('sub4', 'sub4T'):
    nsub = 4; m.opt.timestep = DT / nsub
  if arm == 'sub4T':   # floor every solref time constant at the base refsafe value 2*DT (contact-consistent, as JF_TC)
    import pace_tasks; pace_tasks.tc_floor(m, 2 * DT)
  if arm == 'tgate':
    tgate_patch.enable(5e-4)
  mx = mjx.put_model(m, impl='jax', contact_approximation=t0.contact_approx, contact_smoothing=0.0)
  ellip = arm == 'ellip'

  def one(d):
    d = mjx.step(mx, d)
    c = d._impl.contact
    efc = d._impl.efc_force
    return d, c.geom, c.dist, c.frame, c.efc_address, c.dim, c.friction, efc

  jone = jax.jit(one)

  def step(x, u):
    d = mjx.make_data(mx, impl=mx.impl).replace(qpos=jp.asarray(x[:m.nq]), qvel=jp.asarray(x[m.nq:m.nq + m.nv]),
                                                ctrl=jp.asarray(u - off))   # model ctrl is relative to u_offset
    F = np.zeros(3); padrows = []
    for _ in range(nsub):
      d, geom, dist, frame, ea, dim, fric, efc = jone(d)
      geom, dist, frame, ea, dim, fric, efc = map(np.asarray, (geom, dist, frame, ea, dim, fric, efc))
      for i in range(len(dist)):
        g0, g1 = int(geom[i, 0]), int(geom[i, 1])
        if ea[i] < 0 or not ({g0, g1} & {CUBE}) or not ({g0, g1} & PADS):
          continue
        sgn = 1.0 if g1 == CUBE else -1.0
        n, t1, t2 = frame[i, 0], frame[i, 1], frame[i, 2]
        if ellip:
          f = efc[ea[i]:ea[i] + 3]; fv = f[0] * n + f[1] * t1 + f[2] * t2; fe = f
        else:
          mu = fric[i, :2]; fe = efc[ea[i]:ea[i] + 4]
          fv = (fe[0] * (n + mu[0] * t1) + fe[1] * (n - mu[0] * t1) + fe[2] * (n + mu[1] * t2) + fe[3] * (n - mu[1] * t2))
        F += sgn * fv / nsub
        padrows.append((dist[i], np.abs(fe).sum()))
    xn = np.concatenate([np.asarray(d.qpos), np.asarray(d.qvel)])
    return xn, F, padrows

  return step, nsub


def check_vs_simtrue(step):
  import simtools
  simtools._TRUE.clear()
  x, u = state_ctrl(1e-3, 0.2)
  xs = np.asarray(simtools.sim_true(t0, (u - off)[None], x0=x))
  xn, _, _ = step(x, u)
  return float(np.max(np.abs(xs[1] - xn)))


say(f'E0-b part 1 sweep test  {time.strftime("%Y-%m-%d %H:%M")}  task {TASK} s0  dt {DT}  cube mass {mass:.3f} kg  weight {WEIGHT:.3f} N')
say(f'wrist z servo kp {kp:.0f} kv {kv:.0f}; pad friction combined mu (pad-cube) = {max(1.2, 0.8)}; cone {m0.opt.cone} (0 = pyramidal)')
say('edge activation (true law, smoothing 0, tau = 0): phi0 + dt (v_n +- mu v_t) < 0 -> predicted active when mu v_t dt > gap')
for arm in ARMS:
  tt = time.time(); step, nsub = make(arm)
  say(f'\n== arm {arm}  (substeps {nsub})')
  if arm == 'base':
    say(f'   check: one mjx.step vs simtools.sim_true (gap 1 mm, 0.2 m/s): max |dx| = {check_vs_simtrue(step):.2e}')
  say('   gap_mm  v_m/s | pad->cube force on cube [x y z] N   |F|/W  Fz/W | cube dv [x y z] mm/s   cube dz um | wrist vz after | pad rows: (dist mm, sum|f_e|)')
  for g in GAPS:
    for v in VS:
      x, u = state_ctrl(g, v)
      xn, F, rows = step(x, u)
      dv = 1e3 * (xn[VA:VA + 3] - x[VA:VA + 3]); dz = 1e6 * (xn[A + 2] - x[A + 2])
      rs = ' '.join(f'({1e3*dd:.2f},{f:.2f})' for dd, f in rows)
      say(f'   {1e3*g:6.1f} {v:6.2f} | [{F[0]:7.3f} {F[1]:7.3f} {F[2]:7.3f}] {np.linalg.norm(F)/WEIGHT:6.2f} {F[2]/WEIGHT:6.2f} | '
          f'[{dv[0]:7.1f} {dv[1]:7.1f} {dv[2]:7.1f}] {dz:8.1f} | {xn[VWZ]:6.3f} | {rs}')
  say(f'   ({time.time() - tt:.0f} s)')
tgate_patch.disable()
if OUT:
  open(OUT, 'w').write('\n'.join(lines) + '\n')
