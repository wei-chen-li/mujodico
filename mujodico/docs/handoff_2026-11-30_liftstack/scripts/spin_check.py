"""Is the free-bar spin growth an integrator effect?  From the TGATE judge state of BB20N s8 at k=22 (bar airborne,
20 rad/s), roll 40 steps of the plan's controls in native MuJoCo with implicitfast (the model's), implicit, RK4, and
implicitfast at dt/10; report bar |omega| and kinetic energy of the bar."""
import sys
sys.path.insert(0, 'mujodico/docs/handoff_2026-11-30_liftstack/scripts')
from e0common import *  # noqa
P = 'mujodico/docs/handoff_2026-11-30_allegro/results/gpu/plans/BB20N_AllegroBBarLift20H_{}.npz'
configure('tgate_0.5'); t = T.TASKS['AllegroBBarLift20H'](8); J = Judge(t); m0 = t.model
us = np.load(P.format(8))['us']; X, _ = J.rollout(t, us); K = 22
j = [i for i in range(m0.njnt) if m0.jnt_type[i] == 0][0]; qa, va = m0.jnt_qposadr[j], m0.jnt_dofadr[j]; b = m0.jnt_bodyid[j]
print('bar inertia (principal)', m0.body_inertia[b], 'mass', m0.body_mass[b], 'integrator', m0.opt.integrator, flush=True)
def run(integ, sub=1):
  m = T.TASKS['AllegroBBarLift20H'](8).model; m.opt.integrator = integ; m.opt.timestep /= sub
  d = mujoco.MjData(m); d.qpos[:] = X[K, :m.nq]; d.qvel[:] = X[K, m.nq:m.nq + m.nv]
  out = []
  for k in range(K, K + 40):
    d.ctrl[:] = us[k]
    for _ in range(sub): mujoco.mj_step(m, d)
    out.append(np.linalg.norm(d.qvel[va + 3:va + 6]))
  return out
I = mujoco.mjtIntegrator
for name, integ, sub in (('implicitfast', I.mjINT_IMPLICITFAST, 1), ('implicit', I.mjINT_IMPLICIT, 1), ('RK4', I.mjINT_RK4, 1), ('implicitfast dt/10', I.mjINT_IMPLICITFAST, 10)):
  w = run(integ, sub)
  print(f'{name:20s} bar |omega| at +1,+10,+20,+40 steps: {w[0]:.1f} {w[9]:.1f} {w[19]:.1f} {w[39]:.3g}', flush=True)
print('judge (MJX) bar |omega| at the same steps:', [round(float(np.linalg.norm(X[K + i, m0.nq + va + 3:m0.nq + va + 6])), 1) for i in (1, 10, 20, 40)])
