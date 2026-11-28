"""Test 2: priced complementarity vs equality-relaxed complementarity, IPOPT.

Both modes use the repo's contact-implicit transcription (dynamics with
explicit contact forces, gap/cone inequalities >= 0, force >= 0) and the same
warm-started outer continuation; they differ only in where the
complementarity products c_i = force_i * gap_i live:

  P (priced):   cost += rho * sum_i c_i          rho  = rho0 * 10^j
  E (equality): c_i - s = 0   (the baseline)     s    = s0 * 10^-j

usage: priced.py <Task> <a:b> <mode P|E> <label> <out.jsonl> [key=value ...]
keys: phases (7) iters (100) p0 (rho0 or s0) gn (0) mu_warm (1e-3) tol (1e-4) verbose (0)
"""
import os, sys, json, time
os.environ.setdefault('IPPAS_EXPORT', '')
import numpy as np
import jax
jax.config.update('jax_enable_x64', True)
import jax.numpy as jp
import cyipopt

from mujodico import mjx, trajopt
from mujodico.examples import methods
from mujodico.examples.methods import util, IppasLiftedMultipleShooting
from mujodico.examples.benchmark_ippas import make_task
from mujodico.trajopt._src.stagewise_nlp_model import StagewiseNLPModel
from mujodico.trajopt._src import abstract_nlp_model as anm
sys.path.insert(0, '/storage/ice1/5/3/gchou3/mujodico-dev/mujodico_transfer_2026-11-24/mujodico-main-dev/mujodico/docs/handoff_2026-11-14/followup/scripts')
import hard_tasks  # noqa: F401

name, rng_, mode, label, out = sys.argv[1:6]
kv = dict(a.split('=') for a in sys.argv[6:])
PH = int(kv.get('phases', 7)); ITERS = int(kv.get('iters', 100))
GN = bool(int(kv.get('gn', 0))); MU_WARM = float(kv.get('mu_warm', 1e-3))
TOL = float(kv.get('tol', 1e-4)); VERB = int(kv.get('verbose', 0))
P0 = float(kv.get('p0', 1e-2 if mode == 'P' else -1))
# optional explicit ladders: pars=1,1,1 (rho or s per phase), mus=0.1,0.01,0 (barrier held at mu per phase; 0 = free)
PARS = [float(q) for q in kv['pars'].split(',')] if 'pars' in kv else None
MUS = [float(q) for q in kv['mus'].split(',')] if 'mus' in kv else None
if PARS: PH = len(PARS)
if MUS: assert len(MUS) == PH
a, b = (int(v) for v in rng_.split(':')) if ':' in rng_ else (int(rng_), int(rng_) + 1)


class CB(anm._CyIpoptCallbacks):
  """No iterate access (IPOPT 3.11 here); just count iterations."""
  def intermediate(self, alg_mod, it, obj, inf_pr, inf_du, mu, *rest):
    self.last = dict(it=it, obj=obj, inf_pr=inf_pr, inf_du=inf_du, mu=mu)
    return True


def make_problem(nlp):
  cb = CB(nlp)
  lb, ub = anm._validate_bounds(nlp.var_bounds, nlp.num_vars)
  cl, cu = anm._validate_bounds(nlp.constraint_bounds, nlp.num_constraints)
  prob = cyipopt.Problem(n=nlp.num_vars, m=nlp.num_constraints, problem_obj=cb,
                         lb=lb, ub=ub, cl=cl, cu=cu)
  cb._problem = prob
  return prob, cb


def build(task):
  trans = methods.ContactImplicitTranscription(task)
  S = trajopt.LocalComplementarityConstraint.Side
  off = {S.X: 0, S.U: trans.nx, S.XNEXT: trans.nx + trans.nw, S.INEQ: 2 * trans.nx + trans.nw}
  cidx = np.asarray([[off[s] + i for s, i in pair] for pair in trans.local_complementarity.pairs])

  def comp(x, w, xn):
    lv = jp.concatenate((x, w, xn, trans.local_inequality(x, w, xn)))
    t = lv[cidx]
    return t[:, 0] * t[:, 1]

  if mode == 'P':
    cost = lambda x, w, xn, k, p: trans.stage_cost(x, w, p[0]) + p[1] * jp.sum(comp(x, w, xn))
    eq = lambda x, w, xn, k, p: xn - trans.dynamics(x, w)
  else:
    cost = lambda x, w, xn, k, p: trans.stage_cost(x, w, p[0])
    eq = lambda x, w, xn, k, p: jp.concatenate((xn - trans.dynamics(x, w), comp(x, w, xn) - p[1]))
  nlp = StagewiseNLPModel(
      N=trans.N, nx=trans.nx, nu=trans.nw, local_cost=cost,
      terminal_cost=lambda x, p: trans.terminal_cost(x, p[0]),
      initial_equality_constraint=lambda x, p: x - p[0].x_0,
      local_equality_constraint=eq,
      local_inequality_constraint=lambda x, w, xn, k, p: trans.local_inequality(x, w, xn),
      x_bounds=trans.x_bounds, u_bounds=trans.w_bounds, gauss_newton=GN,
      params=(trans.params, jp.asarray(1.0)))
  diag = jax.jit(lambda xs, ws: (
      jax.vmap(comp)(xs[:-1], ws, xs[1:]),
      jax.vmap(lambda x, w, xn: xn - trans.dynamics(x, w))(xs[:-1], ws, xs[1:]),
      jax.vmap(trans.local_inequality)(xs[:-1], ws, xs[1:])))
  return trans, nlp, diag


trans = nlp = None
for seed in range(a, b):
  task = make_task(name, seed)
  if trans is None:
    trans, nlp, diag = build(task)
    truem = IppasLiftedMultipleShooting(task)   # true (unsmoothed MJX) law replay
    nq, nv, nu = task.model.nq, task.model.nv, task.nu
    mdl = mjx.put_model(task.model, impl='jax', contact_approximation=task.contact_approx, contact_smoothing=1e-6)
    d0 = mjx.make_data(mdl, impl=mdl.impl)
    dist_fn = jax.jit(jax.vmap(lambda x: mjx.fwd_position(mdl, d0.replace(qpos=x[:nq], qvel=x[nq:nq + nv]))._impl.contact.dist))
  else:
    trans.update(task); truem.update(task)
  sc = lambda x: float(util.state_cost(task.Q, task.x_goal, x, task.quaternion_w_idxs))
  N = trans.N
  xs = np.tile(np.asarray(task.x_0), (N + 1, 1))
  ws = np.zeros((N, trans.nw))
  v = nlp._pack(xs, ws); lam, zl, zu = [], [], []
  p0 = P0 if P0 > 0 else float(task.contact_smoothing)
  hist = []; tic = time.perf_counter(); tot_it = 0
  for j in range(PH):
    par = PARS[j] if PARS else p0 * 10.0 ** (j if mode == 'P' else -j)
    nlp.set_params((trans.params, jp.asarray(par)))
    prob, cb = make_problem(nlp)
    opts = dict(max_iter=ITERS, tol=TOL, print_level=5 if VERB else 0, sb='yes')
    if j > 0:
      opts.update(warm_start_init_point='yes', mu_init=MU_WARM,
                  warm_start_bound_push=1e-9, warm_start_bound_frac=1e-9,
                  warm_start_slack_bound_push=1e-9, warm_start_slack_bound_frac=1e-9,
                  warm_start_mult_bound_push=1e-9)
    if MUS and MUS[j] > 0:   # hold the barrier: converge to the central-path point at mu
      opts.update(mu_init=MUS[j], mu_target=MUS[j])
    for k_, v_ in opts.items():
      prob.add_option(k_, v_)
    v, info = prob.solve(v, lagrange=lam, zl=zl, zu=zu)
    lam, zl, zu = info['mult_g'], info['mult_x_L'], info['mult_x_U']
    xs, ws = (np.asarray(q) for q in nlp._unpack(v))
    c, dyn, ineq = (np.asarray(q) for q in diag(jp.asarray(xs), jp.asarray(ws)))
    it = getattr(cb, 'last', {}).get('it', -1); tot_it += max(it, 0)
    xt, _ = truem.rollout(xs[0], ws[:, :nu], 0.0)
    h = dict(par=par, mu=(MUS[j] if MUS else None), status=int(info['status']), it=it, goal=sc(xs[-1]), comp_max=float(np.abs(c).max()),
             comp_sum=float(np.abs(c).sum()), dyn=float(np.abs(dyn).max()), ineq_min=float(ineq.min()),
             true_goal=sc(xt[-1]) if np.isfinite(xt).all() else float('inf'),
             fmax=float(np.abs(ws[:, nu:]).max()), t=time.perf_counter() - tic)
    hist.append(h)
    if VERB:
      print(json.dumps(h), flush=True)
  dist = np.asarray(dist_fn(jp.asarray(xs[:-1])))
  xt, _ = truem.rollout(xs[0], ws[:, :nu], 0.0)
  # best phase under the true law (the plan with the lowest true-law goal cost)
  best = min(hist, key=lambda q: q['true_goal'])
  row = dict(task=name, label=label, mode=mode, seed=seed, goal=hist[-1]['goal'], true_goal=hist[-1]['true_goal'],
             ok=hist[-1]['goal'] < 0.01, true_ok=hist[-1]['true_goal'] < 0.01,
             best_true_goal=best['true_goal'], best_par=best['par'],
             comp_max=hist[-1]['comp_max'], dyn=hist[-1]['dyn'], it=tot_it, time=time.perf_counter() - tic,
             ncont=int((dist.min(1) < 0.005).sum()), min_dist=float(dist.min()),
             true_dq=float(np.abs(xt[:, :nq] - xs[:, :nq]).max()) if np.isfinite(xt).all() else float('inf'),
             hist=hist, cfg=dict(pars=PARS, mus=MUS, phases=PH, iters=ITERS, p0=p0, gn=GN, mu_warm=MU_WARM, tol=TOL))
  print(json.dumps({k: v_ for k, v_ in row.items() if k != 'hist'}), flush=True)
  sd = os.environ.get('SAVE_DIR')
  if sd:
    os.makedirs(sd, exist_ok=True)
    np.savez(f'{sd}/{label}_{name}_{seed}.npz', xs=xs, ws=ws, dist=dist, xt=xt)
  with open(out, 'a') as f:
    f.write(json.dumps(row) + '\n')
