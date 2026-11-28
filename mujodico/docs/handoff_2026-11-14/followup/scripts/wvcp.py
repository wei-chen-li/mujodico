"""Windowed, verified contact planning (task-agnostic layer over LMS + IP-PAS).

  1. Split the horizon into windows of ~Tw seconds.
  2. Targets: interpolate the cost-weighted coordinates (diag(Qf) > 0) from x0 to the goal
     (slerp for quaternion blocks).  Nothing task-specific.
  3. Intermediate windows add a soft margin on limited actuated joints to the terminal cost
     (capability preservation; inert for joints far from their limits).
  4. Each window is solved from the TRUE state reached so far (smoothing homotopy recipe,
     deterministic starts, x-held init).
  5. Stitch through the true law: roll the window's controls out under the unsmoothed law;
     the next window starts from that state.  The output controls reproduce the output
     trajectory exactly under the true law.
  6. Verify and escalate: if a window misses its target (target cost > tol_mid) under the
     true law, re-solve it as two half-windows (depth-limited).

usage: wvcp.py <Task> <seeds a:b|list> <label> <out.jsonl> [--Tw 1.0] [--margin 1.0]
       [--split 1] [--starts h2o|one] [--no-stitch] [--save DIR]
"""
import sys, os, json, time, copy, argparse
import numpy as np
from mujodico.examples.benchmark_ippas import make_task
from mujodico.examples.methods import IppasLiftedMultipleShooting, util
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import hard_tasks  # noqa
if os.environ.get('FULL_LAW') == '0':   # timing A/B: contact-only verification rollout
  IppasLiftedMultipleShooting.full_law_rollout = False

ap = argparse.ArgumentParser()
ap.add_argument('task'); ap.add_argument('seeds'); ap.add_argument('label'); ap.add_argument('out')
ap.add_argument('--Tw', type=float, default=1.0)
ap.add_argument('--margin', type=float, default=1.0)
ap.add_argument('--split', type=int, default=1)
ap.add_argument('--starts', default='h2o')
ap.add_argument('--no-stitch', action='store_true')
ap.add_argument('--tol-mid', type=float, default=0.01)
ap.add_argument('--save', default=None)
ap.add_argument('--commit-final', action='store_true')   # commit the whole lookahead once it reaches the goal
ap.add_argument('--inner', default='off')                 # in-loop verified stop: off | accept | all
ap.add_argument('--inner-every', type=int, default=5)
ap.add_argument('--stop-tol', type=float, default=None)
ap.add_argument('--curv', default='full')                 # dynamics curvature: full | x_only (exact, cheaper)
ap.add_argument('--f32d', action='store_true')   # float64 constraint values, float32 MJX derivatives
ap.add_argument('--kkt32', action='store_true')  # factor the KKT system in float32 (float64 iterative refinement)
ap.add_argument('--f32', action='store_true')               # MJX dynamics/contact solve in float32 during planning
ap.add_argument('--sap-tol', type=float, default=None)      # planning contact-solver tolerance (verification stays true law)
ap.add_argument('--probe', action='store_true')            # log the true-law miss after every phase
ap.add_argument('--abandon', type=float, default=0.0)      # give up a start whose miss after --abandon-phase > this x tol_mid
ap.add_argument('--abandon-phase', type=int, default=0)  # stop/commit tolerance (default tol_mid); success stays tol_mid
ap.add_argument('--qf-scale', type=float, default=1.0)   # terminal weight multiplier in windows
ap.add_argument('--escalate', default='split')           # split | qf | qf+split
ap.add_argument('--lazy', action='store_true')    # 2nd start only if the 1st misses (true law)
ap.add_argument('--early', action='store_true')   # stop the homotopy once the true law hits the target
ap.add_argument('--backtrack', type=int, default=0)
ap.add_argument('--overlap', type=int, default=0)
ap.add_argument('--warm', action='store_true')
ap.add_argument('--early-any', action='store_true')
ap.add_argument('--ov-fallback', action='store_true')
ap.add_argument('--lead', type=float, default=0.0)
ap.add_argument('--rev-starts', action='store_true')
ap.add_argument('--horizon', type=int, default=0)   # override the task horizon (capability test)   # try the discovery starts in reverse order  # ask early windows for (1+lead)x the equal share of remaining progress  # lookahead miss -> try the plain one-window solve    # early exit may also stop after the discovery phase
ap.add_argument('--sap-warm', action='store_true')  # start each contact solve in the contact equality from the lifted next state's velocity
ap.add_argument('--esc-diag', action='store_true')  # diagnostic: at full caps run every candidate (log all), keep the first success as S2 does
ap.add_argument('--rand-starts', type=int, default=0)   # extra candidates per window from random piecewise-constant controls
ap.add_argument('--rand-blocks', type=int, default=3)   # random control blocks per window
ap.add_argument('--rand-radius', type=float, default=0.1)   # u_hold tasks: random targets within this of the current pose (others: fraction of ctrl range)
ap.add_argument('--esc-gate', type=float, default=0.0)   # with --cap-escalate: escalate only if the best scaled-cap miss <= this (0: always)
ap.add_argument('--best-phase', action='store_true')   # probe every phase; a candidate's result is its best phase under the true law
ap.add_argument('--dyn-hess', default='')   # per-phase dynamics-curvature weight, e.g. 0,0,1,1,1 (0 = Gauss-Newton on the dynamics, skipped)
ap.add_argument('--cap-escalate', action='store_true')  # a window whose candidates all miss at scaled caps is re-solved at full caps
ap.add_argument('--u-init', default='zero')   # initial control guess per window: zero | ref (task.u_ref, e.g. a hold grasp)
ap.add_argument('--split-last', type=int, default=0)   # split depth for the final window only (0: same as --split)
ap.add_argument('--dt', type=float, default=0.0)   # coarser model timestep (horizon rescaled to the same duration)
ap.add_argument('--smooth', default='')   # per-phase multipliers on the schedule's contact smoothing, e.g. 30,10,1,1,1
ap.add_argument('--iters-scale', type=float, default=1.0)  # scale every phase's iteration cap   # warm-start each window from the previous plan's uncommitted tail   # plan k windows ahead, commit one (receding horizon)  # on a final miss, re-solve from up to this many boundaries back
if __name__ == '__main__':
  A = ap.parse_args()
else:
  A = ap.parse_args(['x', '0', 'x', '/dev/null'])

H3 = json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'H3.json')))
STOP_TOL = A.tol_mid if A.stop_tol is None else A.stop_tol
BASE = {k: v for k, v in H3.items() if k not in ('starts', 'smoothing_schedule')}
SCHED = H3['smoothing_schedule']
STARTS = {'h2o': [{'mu_init': 0.1}, {'mu_init': 1e-3}], 'one': None}[A.starts]
if STARTS and A.rev_starts: STARTS = STARTS[::-1]
SCHED1 = [dict(SCHED[0], mu_init=1e-3)] + SCHED[1:]


def metric_Q(task): return getattr(task, 'metric_Q', task.Q)
def cost(Q, goal, x, task):
  c = float(util.state_cost(Q, goal, x, task.quaternion_w_idxs))
  return c if np.isfinite(c) else np.inf   # a diverged rollout is an infinite miss


def slerp(q0, q1, s):
  q0 = q0 / np.linalg.norm(q0); q1 = q1 / np.linalg.norm(q1)
  d = float(np.dot(q0, q1))
  if d < 0: q1, d = -q1, -d
  if d > 0.9995: q = q0 + s * (q1 - q0); return q / np.linalg.norm(q)
  th = np.arccos(d)
  return (np.sin((1 - s) * th) * q0 + np.sin(s * th) * q1) / np.sin(th)


def target(task, x_from, s, goal=None):
  """Point at fraction s from x_from to `goal` (default: the task goal) on cost-weighted
  coordinates; other coordinates take the goal's values (zero weight, so irrelevant)."""
  goal = task.x_goal if goal is None else goal
  g = goal.copy()
  w = (np.diag(task.Qf) > 0) | (np.diag(task.Q) > 0)
  quat = set()
  for i in task.quaternion_w_idxs:
    quat.update(range(i, i + 4))
    if w[i:i + 4].any():
      g[i:i + 4] = slerp(x_from[i:i + 4], goal[i:i + 4], s)
  for i in np.nonzero(w)[0]:
    if i not in quat:
      g[i] = x_from[i] + s * (goal[i] - x_from[i])
  return g


def window_task(task, x0, goal, H, margin, qf_scale=None):
  t = copy.copy(task)
  object.__setattr__(t, 'Qf', np.asarray(task.Qf) * (A.qf_scale if qf_scale is None else qf_scale))
  object.__setattr__(t, 'x_0', np.asarray(x0).copy())
  object.__setattr__(t, 'x_goal', np.asarray(goal).copy())
  object.__setattr__(t, 'horizon', int(H))
  object.__setattr__(t, 'boundary_margin', float(margin))
  return t


METHODS = {}
TRUE = {}


def solver(t):
  H = t.horizon
  if H not in METHODS:
    sch = SCHED if STARTS else SCHED1
    if getattr(t, 'clear_slack', None) is not None:   # per-phase clearance slack (collision homotopy)
      sch = [dict(q, clear_slack=float(sl)) for q, sl in zip(sch, t.clear_slack)]
    if getattr(t, 'virt_w', None) is not None:        # per-phase virtual-wrench weight (homotopy)
      sch = [dict(q, virt_w=float(v)) for q, v in zip(sch, t.virt_w)]
    if A.smooth:   # stronger smoothing (wider far-field reach) in the early phases
      sch = [dict(q, smoothing=q['smoothing'] * float(f)) for q, f in zip(sch, A.smooth.split(','))]
    if A.dyn_hess:
      sch = [dict(q, hess=[float(f)] + list(q.get('hess', [1, 0, 0]))[1:]) for q, f in zip(sch, A.dyn_hess.split(','))]
    full = [dict(q) for q in sch]
    sch = [dict(q, iters=max(5, int(round(q['iters'] * A.iters_scale)))) for q in sch]
    kw = dict(BASE, smoothing_schedule=sch)
    if STARTS: kw['starts'] = STARTS
    kw['dyn_curvature'] = A.curv
    if A.sap_warm: kw['sap_warmstart'] = True
    if A.f32: kw['mjx_float32'] = True
    if A.f32d: kw['mjx_float32'] = 'deriv'
    if A.kkt32: kw['kkt_float32'] = True
    if A.sap_tol is not None: kw['contact_solver_tol'] = A.sap_tol
    if A.inner != 'off':
      kw['inner_verify'] = dict(Q=np.asarray(metric_Q(t)), tol=STOP_TOL, every=A.inner_every, phases=A.inner)
    METHODS[H] = IppasLiftedMultipleShooting(t, **kw)
    METHODS[H].verify_any_phase = A.early_any
    METHODS[H]._sched_scaled, METHODS[H]._sched_full = sch, full
  else:
    METHODS[H].update(t)
  return METHODS[H]


def true_roll(task, x0, us):
  nr = getattr(task, 'n_real_u', None)
  if nr is not None:   # virtual (planning-only) actuators are never executed
    us = np.asarray(us).copy(); us[:, nr:] = 0.0
  if 'm' not in TRUE: TRUE['m'] = IppasLiftedMultipleShooting(task)
  else: TRUE['m'].update(task)
  return TRUE['m'].rollout(x0, us, 0.0)


LAST = {}


def solve_to(task, x0, goal, H, margin, depth, log, qf_scale=None, warm=None, max_split=None):
  """Solve a window from the true state x0 toward `goal` over H steps.  If the true-law
  end state misses the goal (cost > tol_mid), retry as two half-windows (first to the
  midpoint, with the boundary margin), keeping whichever ends closer.  Returns (xs, us)."""
  qs = A.qf_scale if qf_scale is None else qf_scale
  ms = A.split if max_split is None else max_split
  wt = window_task(task, x0, goal, H, margin, qs)
  m = solver(wt)
  u_init = np.tile(np.asarray(task.u_ref), (H, 1)) if A.u_init == 'ref' else np.zeros((H, task.nu))
  if hasattr(task, 'u_hold'): u_init = np.tile(task.u_hold(x0), (H, 1))   # position-servo tasks: hold still
  init = {'xs': np.tile(x0, (H + 1, 1)), 'us': u_init}
  tol = A.tol_mid
  def hit(_x, u):   # early exit only once the plan is within the (tighter) stop tolerance
    return cost(metric_Q(task), goal, true_roll(task, x0, np.asarray(u))[0][-1], task) <= STOP_TOL
  m.verify_fn = hit if A.early else None
  if A.probe or A.abandon > 0 or A.best_phase:
    m.phase_probe = lambda _x, u: cost(metric_Q(task), goal, true_roll(task, x0, np.asarray(u))[0][-1], task)
  m.abandon_rule = ((lambda i, v: i == A.abandon_phase and v > A.abandon * A.tol_mid)
                    if A.abandon > 0 else None)
  tic = time.perf_counter(); best = None; ph_its = []; ph_pr = []; c_miss = []; c_t = []
  cands = [(s, init) for s in ([[q] for q in STARTS] if (A.lazy and STARTS) else [STARTS])]
  if warm is not None:
    cands = [([STARTS[-1]] if STARTS else None, warm)] + cands
  for k in range(A.rand_starts):   # exploration: random piecewise-constant controls, rolled out
    g = np.random.default_rng(1000 * len(log) + 17 * k + 7 * depth + H)
    mdl = task.model; lo, hi = mdl.actuator_ctrlrange[:, 0], mdl.actuator_ctrlrange[:, 1]
    c0 = task.u_hold(x0) if hasattr(task, 'u_hold') else np.zeros(task.nu)
    rad = A.rand_radius if hasattr(task, 'u_hold') else A.rand_radius * (hi - lo)
    blk = np.clip(c0 + g.uniform(-1, 1, (A.rand_blocks, task.nu)) * rad, lo, hi)
    ur = blk[np.minimum(np.arange(H) * A.rand_blocks // H, A.rand_blocks - 1)]
    xr = true_roll(task, x0, ur)[0]
    if np.isfinite(xr).all(): cands.append(([STARTS[-1]] if STARTS else None, {'xs': xr, 'us': ur}))
  esc = A.cap_escalate and A.iters_scale < 1; n_esc = None; first_ok = None
  if esc: m.smoothing_schedule = m._sched_scaled
  for i_c, (st, ini) in enumerate(cands + (cands if esc else [])):
    if esc and i_c == len(cands) and A.esc_gate > 0 and min(c_miss) > A.esc_gate:
      break                         # every candidate missed by a lot: full caps rarely rescue these; split/fallback instead
    if esc and i_c == len(cands):   # every candidate missed at scaled caps: full caps
      m.smoothing_schedule = m._sched_full; n_esc = len(ph_its)
    m.starts = st
    r = m.solve(ini, verbose=False)
    xs_ = r['xs'] if A.no_stitch else true_roll(task, x0, r['us'])[0]
    mi = cost(metric_Q(task), goal, xs_[-1], task)
    pb = getattr(m, 'probe_best', (np.inf, None, None))
    if A.best_phase and pb[1] is not None and pb[0] < mi:   # an earlier phase hit closer: keep it
      w_ = np.asarray(pb[2]); nu_ = task.nu
      r = dict(r, xs=np.asarray(pb[1]), us=w_[:, :nu_], cfs=w_[:, nu_:])
      xs_ = true_roll(task, x0, r['us'])[0]; mi = cost(metric_Q(task), goal, xs_[-1], task)
      m.returned = 'probe%d' % int(np.argmin([q.get('probe', np.inf) for q in m.phases]))
    if not np.isfinite(xs_).all() and os.environ.get('DUMP_NAN'):
      np.savez(os.environ['DUMP_NAN'] + f'_{len(log)}_{len(ph_its)}.npz', x0=x0, us=np.asarray(r['us']), xs_plan=np.asarray(r['xs']), cfs=np.asarray(r['cfs']), goal=goal)
    ph_its.append([q['iterations'] for q in m.phases])
    c_miss.append(round(float(mi), 5)); c_t.append(round(time.perf_counter() - tic, 2))
    if A.probe or A.abandon > 0 or A.best_phase:
      ph_pr.append([round(q.get('probe', -1), 5) for q in m.phases])
    if best is None or mi < best[0]:
      best = (mi, r, xs_, m.returned)
      LAST['xs'], LAST['us'] = np.asarray(r['xs']), np.asarray(r['us'])
    if mi <= tol:
      if not (A.esc_diag and n_esc is not None): break
      if first_ok is None: first_ok = (mi, r, xs_, m.returned)
  if first_ok is not None: best = first_ok
  m.verify_fn = None; m.starts = STARTS; m.phase_probe = None; m.abandon_rule = None
  if esc: m.smoothing_schedule = m._sched_scaled
  miss, r, xs, ret = best; us = r['us']
  log.append(dict(H=H, depth=depth, margin=margin, qf=qs, returned=ret, its=ph_its, probes=ph_pr, escalated_at=n_esc, cand_miss=c_miss, cand_t=c_t,
                  t=round(time.perf_counter() - tic, 1),
                  plan_miss=cost(metric_Q(task), goal, r['xs'][-1], task), true_miss=miss))
  if miss > A.tol_mid and 'qf' in A.escalate and depth < A.split and qs < 99 * A.qf_scale:
    # re-solve the same window with a 10x terminal weight (target nearly hard)
    xq, uq = solve_to(task, x0, goal, H, margin, A.split, log, qs * 10)
    mq = cost(metric_Q(task), goal, xq[-1], task)
    if mq < miss:
      log.append(dict(qf_accepted=True, depth=depth)); xs, us, miss = xq, uq, mq
  if miss > A.tol_mid and 'split' in A.escalate and depth < ms and H >= 8:
    h1 = H // 2
    xa, ua = solve_to(task, x0, target(task, x0, 0.5, goal), h1, A.margin, depth + 1, log, max_split=ms)
    xb, ub = solve_to(task, xa[-1], goal, H - h1, margin, depth + 1, log, max_split=ms)
    xs2, us2 = np.concatenate([xa, xb[1:]]), np.concatenate([ua, ub])
    if cost(metric_Q(task), goal, xs2[-1], task) < miss:
      log.append(dict(split_accepted=True, depth=depth))
      return xs2, us2
  return xs, us


def subgoal_at(task, k):
  """Task-provided guidance: piecewise path through task.subgoals [(step, state), ...]
  (start (0, x_0), end (N, x_goal)), interpolated on cost-weighted coordinates."""
  pts = [(0, task.x_0)] + list(task.subgoals) + [(task.horizon, task.x_goal)]
  for (k0, a), (k1, b) in zip(pts[:-1], pts[1:]):
    if k <= k1:
      return target(task, a, (k - k0) / max(1, k1 - k0), b)
  return task.x_goal


def main():
 if ':' in A.seeds:
  a, b = map(int, A.seeds.split(':')); SEEDS = range(a, b)
 else:
  SEEDS = [int(s) for s in A.seeds.split(',')]
 for seed in SEEDS:
  task = make_task(A.task, seed)
  if A.dt:   # same duration, coarser steps
    dt0 = task.model.opt.timestep; task.model.opt.timestep = A.dt
    object.__setattr__(task, 'horizon', int(round(task.horizon * dt0 / A.dt)))
  if A.horizon: object.__setattr__(task, 'horizon', A.horizon)
  N = task.horizon; dt = task.model.opt.timestep
  W = max(1, int(round(A.Tw / dt))); K = max(1, int(np.ceil(N / W)))
  bounds = np.linspace(0, N, K + 1).round().astype(int)
  tic = time.perf_counter()
  x = task.x_0.copy(); XS, US, log = [x[None]], [], []; tail = None
  for j in range(K):
    H = int(bounds[j + 1] - bounds[j])
    e = min(j + 1 + A.overlap, K); last = e == K       # plan to boundary e, commit to j+1
    # fraction of the REMAINING path to cover by boundary e (equal progress per window)
    if last: goal = task.x_goal
    elif getattr(task, 'subgoals', None): goal = subgoal_at(task, int(bounds[e]))
    else: goal = target(task, x, min(1.0, (1 + A.lead) * (e - j) / (K - j)))
    Hs = int(bounds[e] - bounds[j]); wi = None
    if A.warm and tail is not None:   # previous plan's uncommitted tail, padded by holding
      tx, tu = tail; n = min(len(tu), Hs)
      wx = np.concatenate([tx[:n + 1], np.tile(tx[n], (Hs - n, 1))]); wx[0] = x
      pad = np.tile(np.asarray(task.u_ref), (Hs - n, 1)) if A.u_init == 'ref' else np.zeros((Hs - n, task.nu))
      if hasattr(task, 'u_hold'): pad = np.tile(task.u_hold(tx[n]), (Hs - n, 1))
      wu = np.concatenate([tu[:n], pad])
      wi = {'xs': wx, 'us': wu}
    fb = A.ov_fallback and e > j + 1
    xs, us = solve_to(task, x, goal, Hs, 0.0 if last else A.margin, A.split if fb else 0, log, warm=wi,
                      max_split=(A.split_last if (last and A.split_last) else None))
    if fb and cost(metric_Q(task), goal, xs[-1], task) > A.tol_mid:
      # lookahead missed its far target: is the plain one-window problem solvable?
      g1 = task.x_goal if j + 1 == K else (subgoal_at(task, int(bounds[j + 1])) if getattr(task, 'subgoals', None) else target(task, x, 1.0 / (K - j)))
      x1, u1 = solve_to(task, x, g1, H, 0.0 if j + 1 == K else A.margin, 0, log)
      c1 = cost(metric_Q(task), g1, x1[-1], task)
      ca = cost(metric_Q(task), g1, true_roll(task, x, us[:H])[0][-1], task)
      log.append(dict(ov_compare=(round(c1, 4), round(ca, 4))))
      # commit the one-window plan only if it ends clearly closer to the
      # one-window target than the lookahead plan's committed part does
      if c1 < 0.5 * ca:
        log.append(dict(ov_fallback=True, window=j))
        XS.append(x1[1:]); US.append(u1); x = x1[-1].copy(); tail = None
        continue
    if (A.commit_final and last and e > j + 1 and np.isfinite(xs).all()
        and cost(metric_Q(task), task.x_goal, xs[-1], task) <= STOP_TOL):
      # the lookahead already reaches the goal under the true law: commit all of it
      log.append(dict(commit_final=True, window=j))
      XS.append(xs[1:]); US.append(us); x = xs[-1].copy()
      break
    tail = None
    if e > j + 1:   # commit the first window only (true-law rollout of its controls)
      if 'xs' in LAST and len(LAST['us']) == Hs:
        tail = (LAST['xs'][H:], LAST['us'][H:])
      us = us[:H]; xs = true_roll(task, x, us)[0]
    if not np.isfinite(xs).all():   # never commit a diverged rollout
      g1 = task.x_goal if j + 1 == K else target(task, x, 1.0 / (K - j))
      xs, us = solve_to(task, x, g1, H, 0.0 if j + 1 == K else A.margin, 0, log)
      if not np.isfinite(xs).all():
        us = np.zeros((H, task.nu)); xs = true_roll(task, x, us)[0]
      log.append(dict(diverged_guard=True, window=j, finite=bool(np.isfinite(xs).all())))
    XS.append(xs[1:]); US.append(us); x = xs[-1].copy()
  # Backtracking: on a final miss, re-solve from earlier true-law window boundaries to the
  # goal over the whole remaining horizon (coarser decomposition), keep the best.
  g_now = cost(metric_Q(task), task.x_goal, XS[-1][-1], task)
  for back in range(2, min(A.backtrack, K) + 1):
    if g_now <= 0.01: break
    b = int(bounds[K - back]); xall = np.concatenate(XS); uall = np.concatenate(US)
    xb, ub = solve_to(task, xall[b], task.x_goal, N - b, 0.0, A.split, log)
    gb = cost(metric_Q(task), task.x_goal, xb[-1], task)
    log.append(dict(backtrack=back, goal=gb))
    if gb < g_now:
      XS, US, g_now = [xall[:b + 1], xb[1:]], [uall[:b], ub], gb
  xs, us = np.concatenate(XS), np.concatenate(US)
  t = time.perf_counter() - tic
  xt, _ = true_roll(task, task.x_0, us)          # full re-rollout: must reproduce xs if stitched
  g_true = cost(metric_Q(task), task.x_goal, xt[-1], task)
  row = dict(task=A.task, label=A.label, seed=seed, K=K, W=W, N=N, true_goal=g_true, true_ok=g_true < 0.01,
             stitch_err=float(np.abs(xt - xs).max()), solves=sum('H' in q for q in log), time=t, windows=log,
             cfg=dict(Tw=A.Tw, margin=A.margin, split=A.split, starts=A.starts, stitch=not A.no_stitch,
                      qf_scale=A.qf_scale, escalate=A.escalate, lazy=A.lazy, early=A.early,
                      backtrack=A.backtrack, overlap=A.overlap, warm=A.warm,
                      commit_final=A.commit_final, stop_tol=STOP_TOL, curv=A.curv, f32=A.f32, f32d=A.f32d, kkt32=A.kkt32, sap_tol=A.sap_tol, abandon=A.abandon, abandon_phase=A.abandon_phase, inner=A.inner, inner_every=A.inner_every, early_any=A.early_any, iters_scale=A.iters_scale, cap_escalate=A.cap_escalate, sap_warm=A.sap_warm, ov_fallback=A.ov_fallback, lead=A.lead, rev_starts=A.rev_starts, u_init=A.u_init, rand_starts=A.rand_starts, rand_blocks=A.rand_blocks, rand_radius=A.rand_radius, esc_gate=A.esc_gate, best_phase=A.best_phase, dyn_hess=A.dyn_hess, dt=A.dt, smooth=A.smooth, split_last=A.split_last))
  if A.save:
    os.makedirs(A.save, exist_ok=True)
    np.savez(f'{A.save}/{A.label}_{A.task}_{seed}.npz', xs=xt, us=us, cfs=np.zeros((N, 0)), mult=0.0)
  print(json.dumps(row), flush=True)
  with open(A.out, 'a') as f: f.write(json.dumps(row) + '\n')


if __name__ == '__main__':
  main()
