"""Pilot of "true-residual LMS" (Jacobian smoothing inside the solver; no package edits).

LMS consistency row  cf - Phi(x, u) = 0  with
    VALUES      from the law at smoothing eps_val (0 = the true law)   -> residuals, filter, line search
    DERIVATIVES from the law at smoothing eps_der (1 = planning smoothing)  -> Newton step
using IpPasSolver's deriv_stage_equality hook.  The solver's own infeasibility is then true-law
consistency, so it cannot make progress by exploiting the smoothing; smoothing only shapes the step.

Arms (each a single solve, read at several iteration counts by re-solving prefixes; deterministic ops):
  one-solve from the true-law rollout of zero controls:
     J1  eps_val 0, eps_der 1, barrier (mu0, floor 1e-2)        J2  same, barrier (1e-3, floor 1e-4)
     P1  plain LMS at smoothing 1 (values and derivatives), barrier (mu0, floor 1e-2)   [= recipe R's first burst, continued]
  after R's first burst (20 plain iterations), from the true-law rollout of its controls, barrier (1e-3, 1e-4):
     K1  eps_val 0, eps_der 1       K01  eps_val 0, eps_der 0.1      Q001  plain LMS at smoothing 0.01
usage: js_lms.py <Task> <a:b> <out.jsonl>"""
import os, sys, json
import numpy as np
import jax, jax.numpy as jp
H = '/storage/ice1/5/3/gchou3/mujodico-dev/mujodico_transfer_2026-11-24/mujodico-main-dev/mujodico/docs'
sys.path.insert(0, H + '/handoff_2026-11-22/scripts')
sys.path.insert(0, H + '/handoff_2026-11-14/followup/scripts')
from mujodico.examples.benchmark_ippas import make_task
from mujodico.examples.methods import IppasLiftedMultipleShooting, util
from mujodico.trajopt._src.fatrop_ref import ippas
import hard_tasks  # noqa
from reloc_lms import LMS_KW

name, rng_, out = sys.argv[1:4]
arms_on = os.environ.get('ARMS', 'J1,J2,P1,K1,K01,Q001').split(',')
mu0 = float(os.environ.get('MU0', 1e-3))
a, b = (int(v) for v in rng_.split(':'))
PH = lambda sm, mi, mm: dict(smoothing=sm, iters=100, hess=[1, 0, 0], mu_init=mi, mu_min=mm)
lms = None
for seed in range(a, b):
  task = make_task(name, seed)
  if lms is None:
    lms = IppasLiftedMultipleShooting(task, smoothing_schedule=[PH(1, mu0, 1e-2)], max_iter=100, **LMS_KW)
    trans = lms.transcription
    nu = task.nu; N = task.horizon; ncf = trans.nw - nu
    truem = IppasLiftedMultipleShooting(task)
    s0 = lms.solver
    base_eq = s0.stage_equality
    val_eq = lambda x, w, xn=None, p=None: base_eq(x, w, xn, None if p is None else p[0])
    der_eq = lambda x, w, xn=None, p=None: base_eq(x, w, xn, None if p is None else p[1])
    ni = s0.ni
    js = ippas.IpPasSolver(
        horizon=s0.N, nx=s0.nx, nw=s0.nw, stage_cost=s0.stage_cost, terminal_cost=s0.terminal_cost,
        dynamics=s0.dynamics, stage_equality=val_eq, stage_inequality=s0.stage_inequality,
        ineq_lb=np.zeros(ni), ineq_ub=np.full(ni, np.inf), hessian_mode=s0.hessian_mode,
        linear_backend=s0.linear_backend, options=s0.opt,
        eq_identity_cols=(np.arange(nu, trans.nw) if s0._cond is not None else None),
        check_state=np.asarray(trans.params.x_0), equality_takes_next=s0._eq_next,
        equality_param='contact_smoothing', ineq_param=s0._ineq_param, hessian_rows=s0.hessian_rows,
        dyn_curvature=s0.dyn_curvature, deriv_stage_equality=der_eq)
    cs = trans.contact_smoothing
    def _law_roll(x0, us, eps):
      def step(x, u):
        cf = -trans.stage_equality(x, jp.concatenate([u, jp.zeros(ncf)]), None, eps)
        return trans.dynamics(x, jp.concatenate([u, cf])), (x, cf)
      xN, (X, cfs) = jax.lax.scan(step, x0, us)
      return jp.concatenate([X, xN[None]]), cfs
    law_roll = jax.jit(_law_roll)
    cons = jax.jit(jax.vmap(lambda x, w, eps: trans.stage_equality(x, w, None, eps), in_axes=(0, 0, None)))
  else:
    lms.update(task); truem.update(task)
  Qm = getattr(task, 'metric_Q', task.Q)
  sc = lambda x: float(util.state_cost(Qm, task.x_goal, x, task.quaternion_w_idxs)) if np.isfinite(x).all() else np.inf
  def tg(us):
    X, _ = truem.rollout(task.x_0, us, 0.0)
    return sc(X[-1]) if np.isfinite(X).all() else np.inf
  def start(us, sm):
    X, cf = law_roll(jp.asarray(task.x_0), jp.asarray(us), jp.asarray(cs * sm))
    return np.asarray(X), np.concatenate([us, np.asarray(cf)], 1)
  def prm_js(ev, ed, mi, mm):
    p = dict(lms._params(PH(1.0, mi, mm)))
    p['contact_smoothing'] = jp.asarray([cs * ev, cs * ed])
    return p
  def read(S):
    X = np.array(S.cur.x); W = np.array(S.cur.w)
    th0 = float(np.abs(np.asarray(cons(jp.asarray(X[:-1]), jp.asarray(W), jp.asarray(cs * 0.0)))).mean())
    return dict(it=int(S.it), plan=sc(X[-1]), true=tg(W[:, :nu]), th_true_mean=th0, status=int(S.status)), W
  row = dict(task=name, seed=seed, r0=tg(np.zeros((N, nu))), arms={})
  z = np.zeros((N, nu))
  def sweep(nm, solve, X0, W0, ks):
    res = []
    for k in ks:
      d, W = read(solve(X0, W0, k)); res.append(d)
    row['arms'][nm] = res
    print(seed, nm, [(d['it'], round(d['plan'], 4), round(d['true'], 4), '%.1e' % d['th_true_mean'], d['status']) for d in res], flush=True)
    return W
  ks1 = (10, 20, 30, 40, 60, 100)
  X0, W0 = start(z, 0.0)
  if 'J1' in arms_on: sweep('J1', lambda X_, W_, k: js.solve(prm_js(0.0, 1.0, mu0, 1e-2), X_, W_, max_iter=k), X0, W0, ks1)
  if 'J2' in arms_on: sweep('J2', lambda X_, W_, k: js.solve(prm_js(0.0, 1.0, 1e-3, 1e-4), X_, W_, max_iter=k), X0, W0, ks1)
  Xp, Wp = start(z, 1.0)
  S20 = lms.solver.solve(lms._params(PH(1.0, mu0, 1e-2)), Xp, Wp, max_iter=20)
  u20 = np.array(S20.cur.w)[:, :nu]
  row['burst1_true'] = tg(u20)
  if 'P1' in arms_on: sweep('P1', lambda X_, W_, k: lms.solver.solve(lms._params(PH(1.0, mu0, 1e-2)), X_, W_, max_iter=k), Xp, Wp, ks1)
  ks2 = (5, 10, 20, 40, 60)
  Xt, Wt = start(u20, 0.0)
  if 'K1' in arms_on: sweep('K1', lambda X_, W_, k: js.solve(prm_js(0.0, 1.0, 1e-3, 1e-4), X_, W_, max_iter=k), Xt, Wt, ks2)
  if 'K01' in arms_on: sweep('K01', lambda X_, W_, k: js.solve(prm_js(0.0, 0.1, 1e-3, 1e-4), X_, W_, max_iter=k), Xt, Wt, ks2)
  Xq, Wq = start(u20, 0.01)
  if 'Q001' in arms_on: sweep('Q001', lambda X_, W_, k: lms.solver.solve(lms._params(PH(0.01, 1e-3, 1e-4)), X_, W_, max_iter=k), Xq, Wq, ks2)
  with open(out, 'a') as fo:
    fo.write(json.dumps(row) + '\n')
