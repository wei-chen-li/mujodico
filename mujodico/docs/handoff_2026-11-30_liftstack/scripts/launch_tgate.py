"""E0-b part 2: replay isolated launch steps with TGATE / elliptic cones (knockout rows next to step_iso.py's).
Run from mujodico-main-dev/ after `source pace_env.sh`.

Per event (plan, task, seed, k): the true-law state at k is taken from the plan's full true rollout (simtools.sim_true);
then ONE step of the same control, stepped with mjx.step directly (checked against the recorded X[k+1]):
  base | tgate m_t (local patch, margins 0.5 mm and 2 mm) | ellip (opt.cone elliptic) | base 2 substeps (reference)
Reports A's speed after the step, and the contact decomposition of the force on A at the step: per contact pair
(geoms, start-of-step distance, |force|), and the share of A's contact impulse carried by contacts with dist > 0.
usage: launch_tgate.py [out.txt]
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
import bench_tasks as T, mech_tasks, diag_tasks, fix_tasks, r3_tasks, loc_tasks, pace_tasks  # noqa
import simtools
from mujodico import mjx
import tgate_patch

P = 'mujodico/docs/handoff_2026-11-29_pace/results'
EVENTS = [  # label, plan file, task, seed, k
  ('E2K3A s1 k54', f'{P}/cpu/plans/E2K3A_GripperBlockE2D30G3Y0H_1.npz', 'GripperBlockE2D30G3Y0H', 1, 54),
  ('E2K3L s14 k76', f'{P}/cpu/plans/E2K3L_GripperBlockE2D30G3Y0H_14.npz', 'GripperBlockE2D30G3Y0H', 14, 76),
  ('E1K3A s4 k75', f'{P}/cpu/plans/E1K3A_GripperBlockE1D30G3Y0H_4.npz', 'GripperBlockE1D30G3Y0H', 4, 75),
  ('BF2A s0 k132 (dt 0.025)', f'{P}/fine/plans/BF2A_GripperBlockD30G3Y0F2H_0.npz', 'GripperBlockD30G3Y0F2H', 0, 132),
]
OUT = sys.argv[1] if len(sys.argv) > 1 else None
lines = []
def say(s=''):
  print(s, flush=True); lines.append(s)


def stepper(task_name, seed, arm):
  """One true-law step through the judge's own rollout object (IppasLiftedMultipleShooting.rollout at smoothing 0,
  as simtools.sim_true); contact geometry from mjx.forward at the start state, forces from the rollout's cfs."""
  from mujodico.examples.methods import IppasLiftedMultipleShooting
  from mujodico.trajopt._src.transcriptions import _extract_contact_indices
  tgate_patch.disable()
  t = T.TASKS[task_name](seed); m = t.model
  nsub = 1
  if arm == 'ellip':
    m.opt.cone = mujoco.mjtCone.mjCONE_ELLIPTIC
  if arm.startswith('tgate'):
    tgate_patch.enable(float(arm.split('_')[1]) * 1e-3)
  if arm == 'sub2':
    nsub = 2; m.opt.timestep = m.opt.timestep / 2
  cpu = jax.devices('cpu')[0]
  with jax.default_device(cpu):
    tm = IppasLiftedMultipleShooting(t); tm.update(t)
  mx = mjx.put_model(m, impl='jax', contact_approximation=t.contact_approx, contact_smoothing=0.0)
  cfa, _ = _extract_contact_indices(mx)
  fwd = jax.jit(lambda d: mjx.forward(mx, d))
  ellip = arm == 'ellip'
  A = m.body('cubeA').id

  def run(x, u):
    with jax.default_device(cpu):
      X, cfs = tm.rollout(np.asarray(x, np.float64), np.repeat(np.asarray(u, np.float64)[None], nsub, 0), 0.0)
    X, cfs = np.asarray(X), np.asarray(cfs)
    assert cfs.shape[1] == cfa.size, (cfs.shape, cfa.size)
    contrib = {}
    for j in range(nsub):
      xs = X[j]
      d = fwd(mjx.make_data(mx, impl=mx.impl).replace(qpos=jp.asarray(xs[:m.nq]), qvel=jp.asarray(xs[m.nq:m.nq + m.nv]),
                                                       ctrl=jp.asarray(u)))
      c = d._impl.contact
      geom, dist, frame, ea, dim, fric = map(np.asarray, (c.geom, c.dist, c.frame, c.efc_address, c.dim, c.friction))
      for i in range(len(dist)):
        b0, b1 = m.geom_bodyid[geom[i, 0]], m.geom_bodyid[geom[i, 1]]
        if ea[i] < 0 or A not in (b0, b1):
          continue
        pos = int(np.searchsorted(cfa, ea[i])); assert cfa[pos] == ea[i]
        sgn = 1.0 if b1 == A else -1.0
        n, t1, t2 = frame[i]
        if dim[i] == 1:
          fv = cfs[j, pos] * n
        elif ellip:
          f = cfs[j, pos:pos + 3]; fv = f[0] * n + f[1] * t1 + f[2] * t2
        else:
          mu = fric[i, :2]; fe = cfs[j, pos:pos + 4]
          fv = fe[0] * (n + mu[0] * t1) + fe[1] * (n - mu[0] * t1) + fe[2] * (n + mu[1] * t2) + fe[3] * (n - mu[1] * t2)
        key = (mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, int(geom[i, 0])), mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, int(geom[i, 1])))
        F, dsum = contrib.get(key, (np.zeros(3), []))
        contrib[key] = (F + sgn * fv / nsub, dsum + [float(dist[i])])
    return X[-1], contrib

  return run, m


say(f'E0-b part 2: launch-step replays with TGATE  {time.strftime("%Y-%m-%d %H:%M")}')
for lab, f, task, seed, k in EVENTS:
  t = T.TASKS[task](seed); m0 = t.model
  us = np.load(f)['us']; simtools._TRUE.clear(); tgate_patch.disable()
  X = np.asarray(simtools.sim_true(t, us)); xk = X[k]; u = us[k]
  va = m0.nq + int(m0.jnt_dofadr[m0.joint('cubeA').id])
  say(f'\n== {lab}: {os.path.basename(f)}  dt {m0.opt.timestep}  cube A speed at k {np.linalg.norm(xk[va:va+3]):.3f} -> recorded k+1 {np.linalg.norm(X[k+1, va:va+3]):.2f} m/s')
  for arm in ('base', 'tgate_0.5', 'tgate_2', 'ellip', 'sub2'):
    run, m = stepper(task, seed, arm)
    xn, contrib = run(xk, u)
    sp = np.linalg.norm(xn[va:va + 3]); vv = np.round(xn[va:va + 3], 2)
    extra = f'   (check vs recorded X[k+1]: max |dx| {np.max(np.abs(xn - X[k+1])):.1e})' if arm == 'base' else ''
    say(f'  {arm:10s} A speed after the step {sp:5.2f} m/s {vv}{extra}')
    tot = sum(np.linalg.norm(F) for F, _ in contrib.values()) + 1e-12
    far = sum(np.linalg.norm(F) for F, ds in contrib.values() if min(ds) > 0)
    far_up = sum(F[2] for F, ds in contrib.values() if min(ds) > 0)
    say(f'      force on A from contacts at dist > 0 (start of step): {far:.2f} N of {tot:.2f} N total |F| ({100*far/tot:.0f}%), upward part {far_up:.2f} N')
    for key, (F, ds) in sorted(contrib.items(), key=lambda kv: -np.linalg.norm(kv[1][0]))[:6]:
      if np.linalg.norm(F) < 0.05: continue
      say(f'      {key[0]:>14s} - {key[1]:<14s} dist {1e3*min(ds):7.2f} mm  F on A {np.round(F, 2)}  |F| {np.linalg.norm(F):.2f} N')
tgate_patch.disable()
if OUT:
  open(OUT, 'w').write('\n'.join(lines) + '\n')
