"""Where does the TGATE judge rollout blow up on AllegroBBarLift20H (BB20N s8, s15)?  First step with |qvel| > 5,
and the contacts in the gate's transition band (0 < dist < m_t) at that step and the step before."""
import sys
sys.path.insert(0, 'mujodico/docs/handoff_2026-11-30_liftstack/scripts')
from e0common import *  # noqa
P = 'mujodico/docs/handoff_2026-11-30_allegro/results/gpu/plans/BB20N_AllegroBBarLift20H_{}.npz'
for arm in ('base', 'tgate_0.5', 'tgate_2'):
  configure(arm); t = T.TASKS['AllegroBBarLift20H'](8); J = Judge(t); m = t.model
  mx = mjx.put_model(m, impl='jax', contact_approximation=t.contact_approx, contact_smoothing=0.0)
  fwd = jax.jit(lambda q, v: mjx.forward(mx, mjx.make_data(mx, impl=mx.impl).replace(qpos=q, qvel=v))._impl.contact)
  for s in (8, 15):
    t = T.TASKS['AllegroBBarLift20H'](s); us = np.load(P.format(s))['us']; X, _ = J.rollout(t, us)
    vmax = np.nanmax(np.abs(np.nan_to_num(X[:, m.nq:], nan=1e30)), axis=1)
    bad = np.nonzero(vmax > 5)[0]
    k = int(bad[0]) if bad.size else None
    print(f'[{arm}] s{s}: max |qvel| over rollout {vmax.max():.3g}; first |qvel|>5 at k={k}', flush=True)
    if k is None or arm == 'base': continue
    for kk in (k - 1,):
      c = fwd(jp.asarray(X[kk, :m.nq]), jp.asarray(X[kk, m.nq:m.nq + m.nv]))
      dist = np.asarray(c.dist); geom = np.asarray(c.geom)
      nm = lambda g: mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, int(g))
      band = [(nm(geom[i, 0]), nm(geom[i, 1]), round(1e3 * dist[i], 3)) for i in range(len(dist)) if 0 < dist[i] < float(arm.split('_')[1]) * 1e-3]
      print(f'    k={kk}: |qvel| max {vmax[kk]:.3g}; contacts in transition band: {band}', flush=True)
