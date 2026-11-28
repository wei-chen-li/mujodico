"""Stage 2 (HANDOFF_closure.md): single shooting (L-BFGS-B on the smoothed lifted-law rollout, as
../../handoff_2026-11-23_bench/scripts/ssqn.py) with the closure term l_clos added at every knot x_1..x_N, and a ladder
of levels (sigma, ell, g, w).  True-law read-outs every --ro-every iterations; the incumbent = best true metric.
Every level's final controls and the incumbent are saved in ONE npz (us = incumbent, us_L<i> = end of level i).

Default ladder (w0 = --w0):  1:0.10:0:w0, 1:0.05:0:w0, 1:0.02:0:w0/3, 0.1:0.01:0:w0/10, 0.01:0.01:0:0, 1e-3:0.01:0:0
--ladder 'sig:ell:g:w,...' overrides (w may be written as a multiple of w0: '1w0', '0.33w0').
Optional transmission term (stage 4, --wman > 0) is added by trans.py if present.

usage: python closure_ssqn.py <Task> <a:b> <label> <out.jsonl> [--w0 1] [--ffm 0.01] [--iters 150] [--ro-every 10]
        [--start hold|<npz pattern {seed}>] [--ladder ...] [--stop 0.003] [--save-dir DIR] [--dirs force|lift] [--obj uniform|err]
        [--tier A0] [--fixed 1 (no ladder: one level sig 1, ell 0.05, w0, then the zero-w tail)]
"""
import os, sys, json, time
os.environ.setdefault('JAX_PLATFORMS', 'cpu')
HERE = os.path.dirname(os.path.abspath(__file__))
B = os.path.join(HERE, '..', '..', 'handoff_2026-11-23_bench', 'scripts')
sys.path.insert(0, HERE); sys.path.insert(0, B); sys.path.insert(0, os.path.join(HERE, '..', '..', 'handoff_2026-11-22', 'scripts'))
import numpy as np, jax, jax.numpy as jp
jax.config.update('jax_enable_x64', True)
from scipy.optimize import minimize
if os.environ.get('FULLLAW') == '1':   # lift every constraint force (fulllaw_patch v2), as plfv.py
  os.environ['IPPAS_EXPORT'] = ''
  import fulllaw_patch
  fulllaw_patch.apply()
import bench_tasks as T
from reloc_lms import LMS_KW
from simtools import sim_true, metric
from mujodico.examples.methods import IppasLiftedMultipleShooting, util
import closure as CL
import plan_check as PC


def opt(name, default, typ=float):
  a = sys.argv
  return typ(a[a.index(name) + 1]) if name in a else default


def parse_ladder(s, w0):
  out = []
  for lv in s.split(','):
    sg, el, g, w = lv.split(':')
    w = float(w[:-2]) * w0 if w.endswith('w0') else float(w)
    out.append((float(sg), float(el), float(g), w))
  return out


class ClosureSSQN:
  def __init__(self, task, C, ffm=None, man=None):
    self.t = t = task; self.C = C
    kw = dict(LMS_KW)
    if ffm is not None:
      kw['far_field_margin'] = ffm
    self.lms = lms = IppasLiftedMultipleShooting(t, **kw)
    self.N, self.nu = N, nu = t.horizon, t.nu
    lms.rollout(t.x_0, np.zeros((N, nu)), 1.0)
    roll = lms._rollout; self.base = lms.transcription.contact_smoothing; q = t.quaternion_w_idxs
    Q, Qf, R, g, ur = map(jp.asarray, (t.Q, t.Qf, t.R, t.x_goal, t.u_ref)); x0 = jp.asarray(t.x_0)

    def parts(uflat, eps, ell, gb, w, wm):
      U = uflat.reshape(N, nu); X, Cc = roll(x0, U, eps)
      st = jax.vmap(lambda x: util.state_cost(Q, g, x, q))(X[:-1]).sum() + jax.vmap(lambda u: util.control_cost(R, ur, u))(U).sum()
      task_cost = st + util.state_cost(Qf, g, X[-1], q)
      clos = jax.vmap(lambda x: C.cost(x, 1.0, ell, gb))(X[1:]).sum()
      val = task_cost + w * clos
      return jp.where(jp.isfinite(val), val, 1e12), (task_cost, clos)
    self.vg0 = jax.jit(jax.value_and_grad(parts, has_aux=True))
    self.man = man
    if man is not None:   # transmission term (stage 4): forward-mode local gradients, mapped through the rollout by a VJP
      def roll_vjp(uflat, eps, gX):
        _, vjp = jax.vjp(lambda z: roll(x0, z.reshape(N, nu), eps)[0], uflat)
        return vjp(gX)[0]
      self.rollX = jax.jit(lambda uflat, eps: roll(x0, uflat.reshape(N, nu), eps)[0])
      self.roll_vjp = jax.jit(roll_vjp)

    def vg(uflat, eps, ell, gb, w, wm):
      (v, aux), gr = self.vg0(uflat, eps, ell, gb, w, wm)
      if self.man is None or float(wm) == 0.0:
        return (v, aux), gr
      X = self.rollX(uflat, eps)
      lm, gX, gU = self.man(X, uflat.reshape(N, nu), eps)
      gr = gr + wm * (self.roll_vjp(uflat, eps, gX) + gU.ravel())
      return (v + wm * lm, aux + (lm,)), gr
    self.vg = vg
    lb, ub = t.u_bounds
    self.bounds = list(zip(np.tile(lb, N), np.tile(ub, N)))

  def true_X(self, U):
    return sim_true(self.t, U)

  def true_metric(self, U):
    X = self.true_X(U)
    return metric(self.t, X[-1]) if np.isfinite(X).all() else float('inf')

  def solve(self, U0, ladder, iters, ro_every=10, stop=0.003, wm=0.0):
    t = self.t; U = np.array(U0, float)
    best = dict(r=self.true_metric(U), U=U.copy(), at=('start', 0))
    log = []; n_it = 0; tic = time.time(); Us = []

    class Done(Exception):
      pass

    for li, (s, ell, gb, w) in enumerate(ladder):
      args = (jp.asarray(self.base * s), jp.asarray(ell), jp.asarray(gb), jp.asarray(w), jp.asarray(wm))
      k = [0]

      def f(u):
        (v, aux), gr = self.vg(jp.asarray(u), *args)
        return float(v), np.asarray(gr, np.float64)

      def cb(u):
        k[0] += 1
        if k[0] % ro_every == 0:
          r = self.true_metric(u.reshape(self.N, self.nu))
          if r < best['r']:
            best.update(r=r, U=u.reshape(self.N, self.nu).copy(), at=(li, k[0]))
          if best['r'] <= stop:
            raise Done()
      try:
        res = minimize(f, U.ravel(), jac=True, method='L-BFGS-B', bounds=self.bounds, callback=cb, options=dict(maxiter=iters))
        U = res.x.reshape(self.N, self.nu); msg = res.message[:24]
      except Done:
        msg = 'stop'
        U = best['U'].copy()
      (Jv, aux_), _ = self.vg(jp.asarray(U.ravel()), *args)
      tc, cl = aux_[0], aux_[1]; lman = float(aux_[2]) if len(aux_) > 2 else None
      X = self.true_X(U)
      r = metric(t, X[-1]) if np.isfinite(X).all() else float('inf')
      if r < best['r']:
        best.update(r=r, U=U.copy(), at=(li, k[0]))
      chk = PC.check(t, U, X)
      ob = list(chk['objects'].values())[0]
      n_it += k[0]; Us.append(U.copy())
      log.append(dict(level=li, sig=s, ell=ell, g=gb, w=w, its=k[0], J=round(float(Jv), 4), task=round(float(tc), 4),
                      clos=round(float(cl), 3), man=lman, true=round(r, 4), best=round(best['r'], 4), msg=msg, held_frac=ob['held_frac'],
                      carried=ob['carried'], s_end=ob['s_end'], dmin=ob['dmin'], cls=ob['cls'], vmax=ob['vmax']))
      print('  ', json.dumps(log[-1]), flush=True)
      if best['r'] <= stop:
        break
    return best, log, n_it, time.time() - tic, Us


def main():
  name = sys.argv[1]; a, b = (int(v) for v in sys.argv[2].split(':')); label = sys.argv[3]; out = sys.argv[4]
  w0 = opt('--w0', 1.0); ffm = opt('--ffm', 0.01); iters = opt('--iters', 150, int); ro = opt('--ro-every', 10, int)
  start = opt('--start', 'hold', str); stop = opt('--stop', 0.003)
  save = opt('--save-dir', os.environ.get('SAVE_DIR', os.path.join(HERE, '..', 'results', 'closure', 'plans')), str)
  default = '1:0.10:0:1w0,1:0.05:0:1w0,1:0.02:0:0.333w0,0.1:0.01:0:0.1w0,0.01:0.01:0:0,1e-3:0.01:0:0'
  if opt('--fixed', 0, int):
    default = '1:0.05:0:1w0,0.01:0.01:0:0,1e-3:0.01:0:0'
  ladder = parse_ladder(opt('--ladder', default, str), w0)
  wm = opt('--wman', 0.0)
  for seed in range(a, b):
    t = T.TASKS[name](seed)
    C = CL.Closure(t, tier=opt('--tier', 'A0', str), dirs=opt('--dirs', 'force', str), obj=opt('--obj', 'uniform', str))
    man = None
    if wm > 0:
      import trans
      man = trans.make_man_local(t, C, k=opt('--man-k', 2, int), ffm=ffm)
    S = ClosureSSQN(t, C, ffm=ffm, man=man)
    U0 = np.zeros((t.horizon, t.nu)) if start == 'hold' else np.load(start.format(seed=seed))['us']
    r0 = S.true_metric(U0)
    best, log, n_it, dt, Us = S.solve(U0, ladder, iters, ro, stop, wm=wm)
    chk = PC.check(t, best['U'])
    ob = list(chk['objects'].values())[0]
    held_lv = next((e['level'] for e in log if e['held_frac'] > 0), None)
    row = dict(task=name, label=label, seed=seed, true_goal=best['r'], true_ok=bool(best['r'] < 0.01), start=start, start_goal=r0,
               w0=w0, ffm=ffm, ladder=ladder, iters=iters, its=n_it, time=round(dt, 1), best_at=best['at'], held_level=held_lv,
               check=ob, carried_ok=bool(best['r'] < 0.01 and ob['carried'] and ob['valid']), log=log, wman=wm)
    print(json.dumps(row), flush=True)
    with open(out, 'a') as fh:
      fh.write(json.dumps(row) + '\n')
    os.makedirs(save, exist_ok=True)
    np.savez(os.path.join(save, f'{label}_{name}_{seed}.npz'), us=best['U'], **{f'us_L{i}': u for i, u in enumerate(Us)})


if __name__ == '__main__':
  main()
