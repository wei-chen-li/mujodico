import sys, os, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, jax, jax.numpy as jp
import hard_tasks  # noqa
from mujodico.examples.benchmark_ippas import make_task
from mujodico.examples.methods import IppasLiftedMultipleShooting
T = sys.argv[1]; task = make_task(T, 0); m = IppasLiftedMultipleShooting(task)
for H in (50, 100, 200):
  us = np.zeros((H, task.nu)); m.rollout(task.x_0, us, 0.0)
  ts = []
  for _ in range(5):
    t = time.perf_counter(); m.rollout(task.x_0, us, 0.0); ts.append(time.perf_counter() - t)
  f = m._rollout; eps = jp.asarray(0.0); xj = jp.asarray(task.x_0); uj = jp.asarray(us)
  t = time.perf_counter()
  for _ in range(5): r = f(xj, uj, eps)
  jax.block_until_ready(r); dev = (time.perf_counter() - t) / 5
  print(f'{T} rollout H={H}: {min(ts)*1e3:.1f} ms (host api), {dev*1e3:.1f} ms device-only, {dev/H*1e3:.2f} ms/step', flush=True)
