"""Per-contact view of ONE true-law step (the SAP solve inside true_step): geoms, signed distance, contact normal, normal force.
usage: contact_forces.py <plan npz> <Task> <seed> <k>"""
import os, sys
exec(open('mujodico/docs/handoff_2026-11-29_pace/scripts/carry_probe.py').read().split('D, lab, task, seeds')[0])
import jax, jax.numpy as jp
from mujodico import mjx
f, task, s, k = sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4])
t = T.TASKS[task](s); m = t.model; us = np.load(f)['us']; X = np.asarray(sim_true(t, us)); x = X[k]; u = us[k]
mx = mjx.put_model(m, impl='jax', contact_approximation=t.contact_approx, contact_smoothing=0.0)
d = mjx.make_data(mx, impl=mx.impl).replace(qpos=jp.asarray(x[:m.nq]), qvel=jp.asarray(x[m.nq:m.nq + m.nv]), ctrl=jp.asarray(u))
d = jax.jit(mjx.forward)(mx, d)
c = d._impl.contact; efc = np.asarray(d._impl.efc_force); ea = np.asarray(c.efc_address); dim = np.asarray(c.dim)
dist = np.asarray(c.dist); frame = np.asarray(c.frame); geom = np.asarray(c.geom)
name = lambda g: mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, int(g))
print(f'{os.path.basename(f)} k={k}: A z {1e3*x[T._qpos_adr(m,"cubeA")+2]:.1f} mm, ncon {len(dist)}')
rows = []
for i in range(len(dist)):
  if ea[i] < 0: continue
  nrows = 1 if dim[i] == 1 else 2 * (dim[i] - 1)
  fr = efc[ea[i]:ea[i] + nrows]; fsum = float(np.abs(fr).sum())
  if fsum > 1e-3 or dist[i] < 0.002:
    rows.append((fsum, name(geom[i, 0]), name(geom[i, 1]), 1e3 * dist[i], np.round(frame[i, 0], 2)))
for fs, g1, g2, dd_, n in sorted(rows, key=lambda r: -r[0])[:14]:
  print(f'   {g1:>16s} - {g2:<16s} dist {dd_:7.2f} mm  normal {n}  |efc| {fs:9.3f}')
