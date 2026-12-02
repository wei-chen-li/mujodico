"""Follow the TGATE judge rollout (BB20N s8/s15) to the blow-up: per step the dof with max |qvel| (judge), and the
same state stepped by (a) TGATE SAP velocity, (b) base-law SAP velocity, (c) TGATE with 200 iterations."""
import sys
sys.path.insert(0, 'mujodico/docs/handoff_2026-11-30_liftstack/scripts')
from e0common import *  # noqa
import tgate_patch
P = 'mujodico/docs/handoff_2026-11-30_allegro/results/gpu/plans/BB20N_AllegroBBarLift20H_{}.npz'
configure('tgate_0.5'); t = T.TASKS['AllegroBBarLift20H'](8); J = Judge(t); m = t.model
def mk(arm, iters=None):
  configure(arm); mm = T.TASKS['AllegroBBarLift20H'](8).model
  if iters: mm.opt.iterations = iters; mm.opt.tolerance = 1e-12
  mx = mjx.put_model(mm, impl='jax', contact_approximation=t.contact_approx, contact_smoothing=0.0)
  return jax.jit(lambda q, v, u: mjx.step(mx, mjx.make_data(mx, impl=mx.impl).replace(qpos=q, qvel=v, ctrl=u)).qvel)
stT = mk('tgate_0.5'); stB = mk('base'); stT200 = mk('tgate_0.5', 200); configure('tgate_0.5')
dofname = lambda i: m.joint(int(m.dof_jntid[i])).name
for s in (8, 15):
  tt = T.TASKS['AllegroBBarLift20H'](s); us = np.load(P.format(s))['us']
  configure('tgate_0.5'); X, _ = J.rollout(tt, us)
  print(f'\n== s{s}', flush=True)
  for k in range(9, us.shape[0]):
    vJ = X[k + 1, m.nq:m.nq + m.nv]
    if not np.isfinite(X[k]).all(): print(f'  k{k}: state non-finite'); break
    q, v, u = jp.asarray(X[k, :m.nq]), jp.asarray(X[k, m.nq:m.nq + m.nv]), jp.asarray(us[k])
    a, b, c = (np.asarray(f(q, v, u)) for f in (stT, stB, stT200))
    i = int(np.nanargmax(np.abs(np.nan_to_num(vJ, nan=1e30))))
    print(f'  k{k}: judge max|qvel| {np.nanmax(np.abs(vJ)):.3g} ({dofname(i)} dof{i}) | SAP tgate {np.nanmax(np.abs(a)):.3g}  '
          f'SAP base {np.nanmax(np.abs(b)):.3g}  SAP tgate it200 {np.nanmax(np.abs(c)):.3g}', flush=True)
    if not np.isfinite(vJ).all() or np.nanmax(np.abs(vJ)) > 1e4: break
