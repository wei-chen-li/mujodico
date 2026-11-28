"""Per-iteration cost breakdown of one IP-PAS window solve (as configured by wvcp).
usage: iterprof.py <Task> <seed> [H]"""
import sys, os, time
T, seed = sys.argv[1], int(sys.argv[2]); H = int(sys.argv[3]) if len(sys.argv) > 3 else 100
sys.argv = ['wvcp.py', T, str(seed), 'x', '/dev/null'] + os.environ.get('WV_ARGS', '').split()
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, jax, jax.numpy as jp
import wvcp
wvcp.A = wvcp.ap.parse_args(sys.argv[1:])   # module import ignores argv otherwise
from wvcp import make_task, window_task, solver, target
task = make_task(T, seed); K = int(np.ceil(task.horizon / H * 2))
m = solver(window_task(task, task.x_0, target(task, task.x_0, 2 / K), H, 1.0))
sv = m.solver; sv.export_dir = None   # need the full State here
ph = m._phase(m.smoothing_schedule[1]); prm = m._params(ph)
init_x = np.tile(task.x_0, (H + 1, 1)); init_w = np.zeros((H, sv.nw))
def bench(f, *a, n=20):
  r = f(*a); jax.block_until_ready(r)
  t = time.perf_counter()
  for _ in range(n): r = f(*a)
  jax.block_until_ready(r); return (time.perf_counter() - t) / n * 1e3
# total per iteration
S = sv.solve(prm, init_x, init_w, max_iter=60)
t = time.perf_counter(); S = sv.solve(prm, init_x, init_w, max_iter=60); jax.block_until_ready(S.cur.x)
tot = (time.perf_counter() - t) / int(S.it) * 1e3
# rebuild a state with lin to time the pieces on a realistic iterate
it = S.cur
lin_f = jax.jit(lambda it_: sv._linearize(it_, prm))
val_f = jax.jit(lambda x, w, s: sv._values(x, w, s, prm))
val4 = jax.jit(jax.vmap(lambda x, w, s: sv._values(x, w, s, prm)))
lin = lin_f(it)
x4 = jp.stack([it.x] * sv._K); w4 = jp.stack([it.w] * sv._K); s4 = jp.stack([it.s] * sv._K)
cons_f = jax.jit(lambda x, w: jax.vmap(sv._cons, in_axes=(0, 0, 0, None))(x[:-1], w, x[1:], prm))
# search direction on the solved state (needs S.lin current)
S2 = S._replace(lin=lin)
sd_f = jax.jit(lambda S_: sv._search_dir(S_, sv._active(S_))[0].dir.dx)
print(f'{T} H={H}: per-iteration total {tot:.1f} ms over {int(S.it)} its (K={sv._K} line-search batch)')
print(f'  linearize        {bench(lin_f, it):6.1f} ms')
print(f'  constraint eval  {bench(cons_f, it.x, it.w):6.1f} ms  (one trajectory: MJX forward+SAP per step)')
print(f'  values x1        {bench(val_f, it.x, it.w, it.s):6.1f} ms')
print(f'  values x{sv._K} (vmap) {bench(val4, x4, w4, s4):6.1f} ms')
print(f'  search direction {bench(sd_f, S2):6.1f} ms  (assemble + PAS KKT, incl. inertia retries)')
# ---- linearize split ----
x, w = it.x, it.w
def jac_part(x, w):
  def stage(xk, wk, xnk):
    jac, val = jax.jacfwd(lambda a, b: (sv._cons(a, b, xnk, prm),) * 2, argnums=(0, 1), has_aux=True)(xk, wk)
    return val, jac[0], jac[1]
  return jax.vmap(stage)(x[:-1], w, x[1:])
def hess_d(x, w):
  def lag_d(xk, wk, ydk, ygk):
    return jp.dot(ydk, sv.dynamics(xk, wk)) + jp.dot(ygk, sv.stage_inequality(xk, wk))
  return jax.vmap(jax.hessian(lag_d, argnums=(0, 1)))(x[:-1], w, it.y.cd, it.y.cg)
def cost_h(x, w):
  c = lambda a, b: sv.stage_cost(a, b, prm)
  return jax.vmap(jax.hessian(c, argnums=(0, 1)))(x[:-1], w)
nu = task.nu
print(f'  dims nx={sv.nx} nw={sv.nw} (nu={nu}, lifted forces={sv.nw - nu}) ne={sv.ne} ni={sv.ni} hessian_mode={sv.hessian_mode} rows={sv.hessian_rows}')
print(f'    jacfwd of constraints  {bench(jax.jit(jac_part), x, w):6.1f} ms')
print(f'    dynamics-row hessian   {bench(jax.jit(hess_d), x, w):6.1f} ms')
print(f'    cost hessian           {bench(jax.jit(cost_h), x, w):6.1f} ms')
