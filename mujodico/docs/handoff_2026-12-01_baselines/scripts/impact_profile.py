"""Profile the IMPACT JAX front end callbacks on one task: time residual / jacobian evaluations and one short solve.

  <impact venv>/bin/python impact_profile.py PushBox2d [outer=3]
"""
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import impact  # noqa: F401,E402
import bl_common as C  # noqa: E402
import numpy as np  # noqa: E402


def main():
  name = sys.argv[1]
  outer = int(sys.argv[2]) if len(sys.argv) > 2 else 3
  C.enable_honest_law()
  task = C.make_task(name, 0)
  from impact.jax import shooting as S
  from mujodico.examples.methods.impact_contact_implicit import ImpactContactImplicit
  m = ImpactContactImplicit(task)
  import methods.impact as MI
  MI._install_cost_sparsity()
  MI.tag_stage(m.stage, task)
  cfg = m.config
  cfg.horizon = m.transcription.N
  cfg.x_0 = np.asarray(m.transcription.params.x_0)
  t0 = time.perf_counter()
  t = S._Transcription(m.stage, cfg, single=False)
  desc = S._description(t, cfg, True)
  lay = S.build_multiple_shooting(m.stage, cfg, jit=True)
  print('build', time.perf_counter() - t0, 'n_opt', lay.n_opt, 'n_params', lay.n_params, flush=True)
  z = np.zeros(lay.n_opt)
  p = np.zeros(lay.n_params)
  p[0] = 1.0
  rng = np.random.default_rng(0)
  rows, cols = S._jacobian_sparsity(desc, t) if False else (None, None)
  desc2 = S._description(t, cfg, True)
  lay2 = S.build_multiple_shooting(m.stage, cfg, jit=True)  # noqa
  # Pattern check: true nonzeros of the dense JAX Jacobian at random points must lie inside the declared pattern.
  import impact.jax.mpcc as MP
  captured = {}
  orig_build = MP.build_mpcc
  def cap(d):
    captured['sp'] = d.jacobian_sparsity
    return orig_build(d)
  S.build_mpcc = cap
  S.build_multiple_shooting(m.stage, cfg, jit=True)
  S.build_mpcc = orig_build
  R, Cc = captured['sp']
  mask = np.zeros((lay.residual(z := np.zeros(lay.n_opt), np.r_[1.0, np.zeros(lay.n_params - 1)]).shape[0], lay.n_opt), bool)
  mask[np.asarray(R), np.asarray(Cc)] = True
  print('declared nnz', mask.sum(), 'of', mask.size, flush=True)
  for trial in range(3):
    zz = np.concatenate([np.asarray(task.xs_init).ravel() + 0.05 * rng.standard_normal(t.state_size),
                         0.1 * rng.standard_normal(lay.n_opt - t.state_size)])
    pp = np.abs(rng.standard_normal(lay.n_params)) + 0.1
    J = np.asarray(lay.jacobian(zz, pp))
    print('pattern check', trial, 'max |J| outside pattern', float(np.abs(J[~mask]).max()), 'true nnz', int((J != 0).sum()), flush=True)
  for nm, fn in (('residual', lay.residual), ('jacobian', lay.jacobian), ('gh', lay.gh)):
    for i in range(3):
      t0 = time.perf_counter()
      out = fn(z, p)
      out = [np.asarray(o) for o in out] if isinstance(out, tuple) else np.asarray(out)
      print(nm, i, f'{time.perf_counter() - t0:.3f}s', getattr(out, 'shape', None), flush=True)
  for k, v in dict(max_outer_iters=outer, print_level=1).items():
    setattr(cfg, k, v)
  t0 = time.perf_counter()
  r = m.solve({'xs': task.xs_init, 'us': task.us_init}, iterations=outer, verbose=True)
  s = r['info']
  print('solve wall', time.perf_counter() - t0, 'solve_time', s.solve_time, 'eval', s.eval_time, 'factor',
        s.factor_time, 'gn', s.total_gn_iterations, flush=True)


if __name__ == '__main__':
  main()
