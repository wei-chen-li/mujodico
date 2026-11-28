"""Check SMOOTH_FORM joint | ke | geom: smoothness term along the cube-lift witness (true-law states).  usage: SMOOTH_FORM=.. python test_smooth_form.py"""
import os, sys
os.environ.setdefault('JAX_PLATFORMS', 'cpu'); os.environ['IPPAS_EXPORT'] = ''; os.environ.setdefault('SMOOTH_KAPPA', '0.01')
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, '..', '..', 'handoff_2026-11-23_bench', 'scripts')); sys.path.insert(0, os.path.join(HERE, '..', '..', 'handoff_2026-11-22', 'scripts'))
import numpy as np, jax, jax.numpy as jp
jax.config.update('jax_enable_x64', True)
import smooth_patch; smooth_patch.apply()
import bench_tasks as T, witnesses as W
from simtools import sim_true
from mujodico.examples.methods import transcription_lifted_multiple_shooting as TL
for name in ('GripperCubeLift', 'PushSphere2d') if len(sys.argv) < 2 else sys.argv[1:]:
  try:
    t = T.TASKS[name](0) if name in T.TASKS else None
  except Exception as e:
    t = None
  if t is None:
    from mujodico.examples import benchmark_ippas as B
    t = B.make_task(name, 0) if hasattr(B, 'make_task') else None
  if t is None: print('skip', name); continue
  tr = TL.LiftedMultipleShootingTranscription(t)
  us = W.WITNESS[name](t) if name in W.WITNESS else np.zeros((t.horizon, t.nu))
  X = sim_true(t, us); w0 = jp.zeros(tr.nw)
  f = jax.jit(jax.vmap(lambda x: tr.stage_cost(x, w0, tr.params)))
  os.environ['SMOOTH_KAPPA'] = os.environ['SMOOTH_KAPPA']
  c = np.asarray(f(jp.asarray(X)))
  g = jax.jit(jax.vmap(jax.grad(lambda x: tr.stage_cost(x, w0, tr.params))))(jp.asarray(X))
  print(name, os.environ.get('SMOOTH_FORM', 'joint'), 'stage cost sum', c.sum().round(4), 'finite grad', bool(np.isfinite(np.asarray(g)).all()), flush=True)
