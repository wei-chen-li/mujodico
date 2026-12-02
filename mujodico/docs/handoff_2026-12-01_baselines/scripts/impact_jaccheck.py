"""Checks for the structured IMPACT Jacobian (methods/impact.py, make_structured_jacobian).

  (a) values:  <impact venv>/bin/python impact_jaccheck.py values PushBox2d PushT2dHard ...
      structured vs the fork's dense jax.jacfwd at random (z, p): max |diff| over the full matrix, plus timings.
  (b) iterates: <impact venv>/bin/python impact_jaccheck.py iterates PushBox2d [outer=20]
      run max_outer_iters=outer with jac=dense and jac=structured from the same init; compare final z and stats.
"""
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import impact  # noqa: F401,E402
import bl_common as C  # noqa: E402
import numpy as np  # noqa: E402
import methods.impact as MI  # noqa: E402


def _layout(name, seed=0):
  from impact.jax import shooting as S
  from mujodico.examples.methods.impact_contact_implicit import ImpactContactImplicit
  task = C.make_task(name, seed)
  m = ImpactContactImplicit(task)
  MI._install_cost_sparsity()
  MI.tag_stage(m.stage, task)
  MI._install_watch()
  MI._install_structured_jac()
  MI._JAC['mode'] = 'structured'
  cfg = m.config
  cfg.horizon = m.transcription.N
  cfg.x_0 = np.asarray(m.transcription.params.x_0)
  t0 = time.perf_counter()
  S.build_multiple_shooting(m.stage, cfg, jit=True)
  return task, m, MI._JAC['last'], time.perf_counter() - t0


def values(names):
  import jax
  print('device', jax.devices()[0].platform, flush=True)
  for name in names:
    task, m, L, tb = _layout(name)
    rng = np.random.default_rng(1)
    nx = task.nx
    ns = (task.horizon + 1) * nx
    print(f'== {name}: n_opt {L["n_opt"]} n_res {L["n_res"]} nnz {len(L["rows"])} colours {L["n_colours"]} '
          f'(build {tb:.1f}s)', flush=True)
    worst = 0.0
    td, ts = [], []
    for trial in range(3):
      z = np.concatenate([np.asarray(task.xs_init).ravel() + 0.02 * rng.standard_normal(ns),
                          0.1 * np.abs(rng.standard_normal(L['n_opt'] - ns))])
      p = np.abs(rng.standard_normal(L['n_params'])) + 0.1
      t0 = time.perf_counter(); Jd = np.array(L['dense'](z, p)); td.append(time.perf_counter() - t0)
      t0 = time.perf_counter(); Js = np.array(L['structured'](z, p)); ts.append(time.perf_counter() - t0)
      diff = float(np.abs(Jd - Js).max())
      scale = float(np.abs(Jd).max())
      worst = max(worst, diff)
      print(f'  trial {trial}: max|J_dense - J_struct| = {diff:.3e} (max|J| {scale:.3e}); '
            f'dense {td[-1]:.3f}s struct {ts[-1]:.3f}s', flush=True)
    print(f'  RESULT {name}: worst diff {worst:.3e}; per-call dense {np.median(td[1:]):.4f}s '
          f'structured {np.median(ts[1:]):.4f}s (first calls incl. compile: {td[0]:.1f}s / {ts[0]:.1f}s)', flush=True)


def iterates(name, outer):
  task = C.make_task(name, 0)
  out = {}
  for mode in ('dense', 'structured'):
    obj = MI.make(name, dict(jac=mode, max_outer_iters=outer, time_limit=0, verbose=True))
    t0 = time.perf_counter()
    r = obj.solve(task, 0)
    z = np.asarray(MI._WATCH['z'])
    out[mode] = (r, z, time.perf_counter() - t0)
    i = r['info']
    print(f'MODE {mode}: wall {out[mode][2]:.1f}s status {i.get("status")} outer {i.get("outer_iterations")} '
          f'inner {i.get("inner_iterations")} gn {i.get("gn_iterations")} obj {i.get("objective")!r} '
          f'dyn {i.get("dynamics_violation")!r} comp {i.get("complementarity_violation")!r} '
          f'eval {i.get("eval_time")} factor {i.get("factor_time")} s/GN {i.get("s_per_gn")}', flush=True)
  (rd, zd, _), (rs, zs, _) = out['dense'], out['structured']
  print('max |z_dense - z_struct| (last GN iterate):', float(np.abs(zd - zs).max()))
  print('max |u_dense - u_struct|:', float(np.abs(rd['us'] - rs['us']).max()))


if __name__ == '__main__':
  C.enable_honest_law()
  if sys.argv[1] == 'values':
    values(sys.argv[2:])
  else:
    iterates(sys.argv[2], int(sys.argv[3]) if len(sys.argv) > 3 else 20)
