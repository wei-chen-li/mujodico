"""Wall time per IP-PAS iteration vs horizon, and vmapped batches."""
import sys, os, json, time, copy, numpy as np, jax, jax.numpy as jnp
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from mujodico.examples.benchmark_ippas import make_task
from mujodico.examples.methods import IppasLiftedMultipleShooting
import hard_tasks  # noqa
T = sys.argv[1]; Hs = [int(h) for h in sys.argv[2].split(',')]; Bs = [int(b) for b in sys.argv[3].split(',')]
H3 = json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'H3.json')))
BASE = {k: v for k, v in H3.items() if k not in ('starts', 'smoothing_schedule')}
ph = H3['smoothing_schedule'][0]
task0 = make_task(T, 0)
for H in Hs:
  t = copy.copy(task0); object.__setattr__(t, 'horizon', H)
  m = IppasLiftedMultipleShooting(t, smoothing_schedule=[ph], **BASE)
  p = m._params(ph); nu = t.nu
  x = np.tile(t.x_0, (H + 1, 1)); w = np.zeros((H, m.transcription.nw))
  S = m.solver.solve(p, x, w, max_iter=2); jax.block_until_ready(S.cur.x)
  tic = time.perf_counter(); S = m.solver.solve(p, x, w, max_iter=40); jax.block_until_ready(S.cur.x)
  dt1 = time.perf_counter() - tic; it = int(S.it)
  print(json.dumps(dict(task=T, H=H, B=1, it=it, s_per_it=dt1 / max(it, 1))), flush=True)
  for B in Bs:
    f = jax.jit(jax.vmap(m.solver._solve_impl, in_axes=(None, 0, 0, None)))
    rng = np.random.default_rng(0)
    xb = jnp.asarray(np.tile(x, (B, 1, 1)) + 1e-3 * rng.standard_normal((B,) + x.shape) * (np.arange(x.shape[0]) > 0)[None, :, None])
    wb = jnp.asarray(np.tile(w, (B, 1, 1)))
    Sb = f(p, xb, wb, jnp.asarray(2)); jax.block_until_ready(Sb.cur.x)
    tic = time.perf_counter(); Sb = f(p, xb, wb, jnp.asarray(40)); jax.block_until_ready(Sb.cur.x)
    dtb = time.perf_counter() - tic; its = np.asarray(Sb.it)
    print(json.dumps(dict(task=T, H=H, B=B, it_max=int(its.max()), it_mean=float(its.mean()), s_per_it=dtb / max(int(its.max()), 1), speedup_vs_serial=dt1 / it * its.sum() / dtb)), flush=True)
