"""Readout census: on stored plans, how often does the judge's true step (forward -> efc_force -> re-integrate) disagree
with SAP's own velocity update (mjx.step) from the same state?  Per step k of the judge's rollout X:
  dv_k = max |v_obj(judge X[k+1]) - v_obj(mjx.step(X[k], u_k))| over the free bodies' linear velocities.
Both use the same model and patch (arm base | tgate_<mm>).  Flags: dv > 0.05 m/s and dv > 0.5 m/s.
usage: readout_census.py <group> <arms comma> <out.jsonl>
groups: lf1, fpjmr, block, bf2a, allegro_bar
"""
import os, sys, glob, json, time
sys.path.insert(0, 'mujodico/docs/handoff_2026-11-30_liftstack/scripts')
from e0common import *  # noqa

G, ARMS, OUT = sys.argv[1], sys.argv[2].split(','), sys.argv[3]
D = 'mujodico/docs'
SPEC = {
  'lf1': [f'{D}/handoff_2026-11-29_pace/results/fine/plans/LF1_GripperCubeLift_*.npz'],
  'fpjmr': [f'{D}/handoff_2026-11-25_mech/results/nx/plans/FPJMR_GripperCubeLift_*.npz'],
  'block': [f'{D}/handoff_2026-11-29_pace/results/cpu/plans/{l}_*.npz' for l in ('E2K3A', 'E2K3L', 'E1K3A')],
  'bf2a': [f'{D}/handoff_2026-11-29_pace/results/fine/plans/BF2A_*.npz'],
  'allegro_bar': [f'{D}/handoff_2026-11-30_allegro/results/gpu/plans/BB20N_AllegroBBarLift20H_*.npz'],
}[G]
files = sorted(f for pat in SPEC for f in glob.glob(pat))


def parse(f):
  b = os.path.basename(f)[:-4]; lab, rest = b.split('_', 1); task, seed = rest.rsplit('_', 1)
  return lab, task, int(seed)


with open(OUT, 'a') as fo:
  for arm in ARMS:
    mod = configure(arm)
    cache = {}
    for f in files:
      lab, task, s = parse(f)
      if task not in T.TASKS:
        print('skip (task not registered):', task, flush=True); continue
      t = T.TASKS[task](s); mod(t.model); m = t.model
      key = (task, m.geom_pos.tobytes(), m.geom_size.tobytes())
      if key not in cache:
        tt = time.time()
        J = Judge(t)
        mx = mjx.put_model(m, impl='jax', contact_approximation=t.contact_approx, contact_smoothing=0.0)
        stepv = jax.jit(jax.vmap(lambda q, v, u: (lambda d: jp.concatenate([d.qpos, d.qvel]))(
            mjx.step(mx, mjx.make_data(mx, impl=mx.impl).replace(qpos=q, qvel=v, ctrl=u)))))
        cache[key] = (J, stepv)
        print(f'[{arm}] built judge + stepper for {task} in {time.time() - tt:.0f} s', flush=True)
      J, stepv = cache[key]
      us = np.load(f)['us']
      X, _ = J.rollout(t, us)
      with jax.default_device(CPU):
        Xm = np.asarray(stepv(jp.asarray(X[:-1, :m.nq]), jp.asarray(X[:-1, m.nq:m.nq + m.nv]), jp.asarray(us)))
      fd = free_dofs(m)
      dv = np.zeros(us.shape[0]); vj = np.zeros(us.shape[0]); vm = np.zeros(us.shape[0])
      for _, vi, _ in fd:
        a_ = np.linalg.norm(X[1:, vi:vi + 3] - Xm[:, vi:vi + 3], axis=1)
        dv = np.maximum(dv, a_)
        vj = np.maximum(vj, np.linalg.norm(X[1:, vi:vi + 3], axis=1)); vm = np.maximum(vm, np.linalg.norm(Xm[:, vi:vi + 3], axis=1))
      finite = bool(np.isfinite(X).all())
      row = dict(group=G, arm=arm, label=lab, task=task, seed=s, n=int(us.shape[0]), finite=finite,
                 n05=int((dv > 0.05).sum()), n5=int((dv > 0.5).sum()), dv_max=float(np.nanmax(dv)),
                 k_max=int(np.nanargmax(dv)), vj_at=float(vj[np.nanargmax(dv)]), vm_at=float(vm[np.nanargmax(dv)]),
                 peak_obj_v=float(np.nanmax(vj)))
      fo.write(json.dumps(row) + '\n'); fo.flush()
      print(f'[{arm}] {lab} {task} s{s}: steps dv>0.05 {row["n05"]:3d}/{row["n"]}  dv>0.5 {row["n5"]:3d}  max dv {row["dv_max"]:.2f} '
            f'at k{row["k_max"]} (judge |v| {row["vj_at"]:.2f}, SAP |v| {row["vm_at"]:.2f})', flush=True)
tgate_patch.disable()
