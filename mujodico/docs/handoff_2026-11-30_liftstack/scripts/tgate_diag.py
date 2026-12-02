"""Step 1 diagnosis: TGATE judge rollout divergence on AllegroBBarLift20H BB20N s8 / s15.
Per step k around the onset: judge step vs SAP velocity (mjx.step) from the judge state, max |qvel| of each, and the
largest-force contacts of the judge step (geoms, dist, gate value s, |f|)."""
import sys
sys.path.insert(0, 'mujodico/docs/handoff_2026-11-30_liftstack/scripts')
from e0common import *  # noqa
from mujodico.trajopt._src.transcriptions import _extract_contact_indices
P = 'mujodico/docs/handoff_2026-11-30_allegro/results/gpu/plans/BB20N_AllegroBBarLift20H_{}.npz'
ARM = sys.argv[1] if len(sys.argv) > 1 else 'tgate_0.5'
configure(ARM); MT = float(ARM.split('_')[1]) * 1e-3 if ARM.startswith('tgate') else None
t = T.TASKS['AllegroBBarLift20H'](8); J = Judge(t); m = t.model
mx = mjx.put_model(m, impl='jax', contact_approximation=t.contact_approx, contact_smoothing=0.0)
cfa, _ = _extract_contact_indices(mx)
fwd = jax.jit(lambda q, v, u: mjx.forward(mx, mjx.make_data(mx, impl=mx.impl).replace(qpos=q, qvel=v, ctrl=u)))
stp = jax.jit(lambda q, v, u: mjx.step(mx, mjx.make_data(mx, impl=mx.impl).replace(qpos=q, qvel=v, ctrl=u)))
nm = lambda g: mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, int(g)) or f'g{int(g)}'
print('opt: cone', m.opt.cone, 'iterations', m.opt.iterations, 'dt', m.opt.timestep, 'njnt', m.njnt, flush=True)
for s in (8, 15):
  t = T.TASKS['AllegroBBarLift20H'](s); us = np.load(P.format(s))['us']; X, cfs = J.rollout(t, us)
  print(f'\n== s{s} [{ARM}]', flush=True)
  for k in range(7, 12):
    x = X[k]; q, v = jp.asarray(x[:m.nq]), jp.asarray(x[m.nq:m.nq + m.nv]); u = jp.asarray(us[k])
    dS = stp(q, v, u); vS = np.asarray(dS.qvel)
    vJ = X[k + 1, m.nq:m.nq + m.nv]
    d = fwd(q, v, u); c = d._impl.contact
    geom, dist, ea, dim = map(np.asarray, (c.geom, c.dist, c.efc_address, c.dim))
    efc = np.asarray(d._impl.efc_force)
    rows = []
    for i in range(len(dist)):
      if ea[i] < 0: continue
      nr = 1 if dim[i] == 1 else 2 * (dim[i] - 1)
      f = efc[ea[i]:ea[i] + nr]
      gate = None if MT is None else float(np.clip(1 - dist[i] / MT, 0, 1))
      rows.append((float(np.abs(f).sum()), nm(geom[i, 0]), nm(geom[i, 1]), 1e3 * dist[i], gate, np.round(f, 2)))
    rows.sort(key=lambda r: -r[0])
    print(f'  k{k}: judge max|qvel| {np.max(np.abs(vJ)):.3g}  SAP max|qvel| {np.max(np.abs(vS)):.3g}  |judge-SAP| {np.max(np.abs(vJ - vS)):.3g}  '
          f'max |efc| {np.max(np.abs(efc)):.3g}  nefc {efc.size}', flush=True)
    for r in rows[:5]:
      print(f'      {r[1]:>14s} - {r[2]:<14s} dist {r[3]:8.3f} mm  s {r[4]}  sum|f| {r[0]:.3g}  f {r[5]}', flush=True)
    if not np.isfinite(vJ).all() or np.max(np.abs(vJ)) > 1e3: break
