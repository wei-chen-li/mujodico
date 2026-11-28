"""Parallel-in-time WVCP: a parareal-style predict/correct sweep over windows.

  Sequential WVCP solves window j only after window j-1 is committed, because window j
  starts from the true state window j-1 reaches.  The sweep removes that dependency:

  predict  every uncommitted window gets a PREDICTED start state:
             sweep 0: the start state with the cost-weighted coordinates moved along the
                      straight-line targets (coarse guess; robot coordinates held);
             later:   the true-law rollout of the previous window's current plan from its
                      own predicted start (the parareal fine propagation).
  solve    all uncommitted windows at once (one vmapped IP-PAS solve per horizon group,
           batch padded to a fixed size so it compiles once); same recipe as sequential
           WVCP: first start, verified early exit, second start only for misses.
  correct  walk forward from the committed true state:
             window c (first uncommitted) started from the exact true state -> commit it
             (with the sequential one-window fallback when its lookahead misses);
             window j > c is committed only if its controls, rolled from the ACTUAL state,
             reach its target as well as they did from the predicted state.
           Stop at the first rejected window; it is re-solved next sweep from its exact
           state.  At least one window commits per sweep, so <= K sweeps; the output is a
           single true-law rollout (exact, like sequential WVCP).

usage: pwvcp.py <Task> <seeds> <label> <out.jsonl> [--width P] [--accept-slack 1.1]
                [--backtrack N] [--save DIR] [--coarse line|hold]
"""
import sys, os, json, time, argparse
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import wvcp
from wvcp import (make_task, window_task, solver, target, true_roll, cost, metric_Q,
                  solve_to, STARTS)

ap = argparse.ArgumentParser()
ap.add_argument('task'); ap.add_argument('seeds'); ap.add_argument('label'); ap.add_argument('out')
ap.add_argument('--width', type=int, default=0)          # windows solved per sweep (0 = all)
ap.add_argument('--accept-slack', type=float, default=1.1)
ap.add_argument('--backtrack', type=int, default=0)
ap.add_argument('--save', default=None)
ap.add_argument('--coarse', default='line')
ap.add_argument('--overlap', type=int, default=1)
ap.add_argument('--no-fallback', action='store_true')
ap.add_argument('--warm', action='store_true')   # re-solve from the window's previous plan first
A = ap.parse_args()
# sequential pieces (fallback, backtracking) run with the V3H settings
W_ = wvcp.A
W_.lazy = True; W_.early = True; W_.overlap = A.overlap; W_.ov_fallback = not A.no_fallback

TOL = W_.tol_mid


def coarse_state(task, j, K):
  """Sweep-0 prediction of the state at boundary j: start state with the cost-weighted
  coordinates moved j/K of the way to the goal (robot coordinates held)."""
  x = task.x_0.copy()
  if A.coarse == 'hold' or j == 0:
    return x
  g = target(task, task.x_0, j / K)
  w = (np.diag(task.Qf) > 0) | (np.diag(task.Q) > 0)
  for i in task.quaternion_w_idxs:
    if w[i:i + 4].any(): w[i:i + 4] = True
  x[w] = g[w]
  return x


def batch_solve(task, probs, js, start, pad, warm=None):
  """probs[j] = dict(x0, goal, Hs, margin).  Solve windows js at once with one start;
  returns {j: (miss from predicted start, us, returned)}."""
  groups = {}
  for j in js: groups.setdefault(probs[j]['Hs'], []).append(j)
  out = {}
  for Hs, g in groups.items():
    items, ver = [], []
    for j in g:
      p = probs[j]
      wt = window_task(task, p['x0'], p['goal'], Hs, p['margin'])
      init = {'xs': np.tile(p['x0'], (Hs + 1, 1)), 'us': np.zeros((Hs, task.nu))}
      if warm is not None and j in warm:   # previous plan, re-rolled from the new start
        wu = warm[j]; xr = true_roll(task, p['x0'], wu)[0]
        if np.isfinite(xr).all(): init = {'xs': xr, 'us': wu}
      items.append((wt, init, start))
      ver.append(lambda _x, u, p=p: cost(metric_Q(task), p['goal'],
                                         true_roll(task, p['x0'], np.asarray(u))[0][-1], task) <= TOL)
    m = solver(window_task(task, probs[g[0]]['x0'], probs[g[0]]['goal'], Hs, probs[g[0]]['margin']))
    res = m.solve_many(items, pad_to=pad[Hs], verify=ver)
    for j, r in zip(g, res):
      p = probs[j]; us = np.asarray(r['us'])
      mi = cost(metric_Q(task), p['goal'], true_roll(task, p['x0'], us)[0][-1], task)
      out[j] = (mi, us, r['returned'], [q['iterations'] for q in r['phases']])
  return out


def plan(task, log):
  N = task.horizon; dt = task.model.opt.timestep
  W = max(1, int(round(W_.Tw / dt))); K = max(1, int(np.ceil(N / W)))
  bounds = np.linspace(0, N, K + 1).round().astype(int)
  xhat = [coarse_state(task, j, K) for j in range(K)]
  P = A.width or K
  # fixed batch size per horizon group (one compile per horizon)
  pad = {}
  for j in range(K):
    e = min(j + 1 + A.overlap, K); Hs = int(bounds[e] - bounds[j])
    pad[Hs] = min(pad.get(Hs, 0) + 1, P)
  c = 0; x = task.x_0.copy(); XS, US = [x[None]], []
  sweeps = 0; prev = {}
  while c < K:
    sweeps += 1; tic = time.perf_counter()
    act = list(range(c, min(K, c + P)))
    probs = {}
    for j in act:
      e = min(j + 1 + A.overlap, K)
      probs[j] = dict(x0=xhat[j], Hs=int(bounds[e] - bounds[j]), e=e, H=int(bounds[j + 1] - bounds[j]),
                      goal=task.x_goal if e == K else target(task, xhat[j], (e - j) / (K - j)),
                      margin=0.0 if e == K else W_.margin)
    # candidates, lazily, each batched over the windows that still miss:
    #   warm (previous plan, small barrier) -> cold start A -> cold start B
    cands = []
    if A.warm and prev:
      cands.append((STARTS[-1], {j: prev[j] for j in act if j in prev and len(prev[j]) == probs[j]['Hs']}))
    cands += [(st, None) for st in STARTS]
    res = {}; n2 = []
    for st, wm in cands:
      todo = [j for j in act if (j not in res or res[j][0] > TOL) and (wm is None or j in wm)]
      if not todo: continue
      r = batch_solve(task, probs, todo, st, pad, wm); n2.append(len(todo))
      for j in todo:
        if j not in res or r[j][0] < res[j][0]: res[j] = r[j]
    prev = {j: res[j][1] for j in act}
    t_solve = time.perf_counter() - tic
    # ---- correction: walk forward through the true law ----
    committed = []; why = None
    for j in act:
      p = probs[j]; mi, us, ret, its = res[j]
      if j > c:
        if mi > TOL:   # a speculative window that misses even from its predicted start
          why = dict(window=j, planned=round(mi, 4)); break
        if not np.array_equal(x, p['x0']):
          ma = cost(metric_Q(task), p['goal'], true_roll(task, x, us)[0][-1], task)
          if not ma <= TOL:   # speculative windows must hit their target from the actual state
            why = dict(window=j, planned=round(mi, 4), actual=round(ma, 4)); break
      H = p['H']; u1 = us[:H]
      if j == c and W_.ov_fallback and p['e'] > j + 1 and mi > TOL:
        # exact window whose lookahead missed: the sequential one-window fallback (V3H)
        g1 = target(task, x, 1.0 / (K - j))
        x1, uf = solve_to(task, x, g1, H, W_.margin, 0, log)
        c1 = cost(metric_Q(task), g1, x1[-1], task)
        ca = cost(metric_Q(task), g1, true_roll(task, x, u1)[0][-1], task)
        log.append(dict(ov_compare=(round(c1, 4), round(ca, 4)), window=j))
        if c1 < 0.5 * ca: u1 = uf; log.append(dict(ov_fallback=True, window=j))
      xs = true_roll(task, x, u1)[0]
      if not np.isfinite(xs).all():
        if j > c:
          why = dict(window=j, nonfinite=True); break
        g1 = task.x_goal if j + 1 == K else target(task, x, 1.0 / (K - j))
        xs, u1 = solve_to(task, x, g1, H, 0.0 if j + 1 == K else W_.margin, 0, log)
        if not np.isfinite(xs).all():
          u1 = np.zeros((H, task.nu)); xs = true_roll(task, x, u1)[0]
        log.append(dict(diverged_guard=True, window=j))
      XS.append(xs[1:]); US.append(u1); x = xs[-1].copy(); committed.append(j)
    c = committed[-1] + 1
    # ---- predict: parareal fine propagation of the current plans ----
    if c < K:
      xhat[c] = x.copy()
      for j in range(c + 1, K):
        pj = j - 1
        if pj in res:
          xr = true_roll(task, xhat[pj], res[pj][1][:probs[pj]['H']])[0][-1]
          if np.isfinite(xr).all(): xhat[j] = xr
    log.append(dict(sweep=sweeps, active=act, second_start=n2, committed=committed, reject=why,
                    misses={j: round(res[j][0], 4) for j in act}, t=round(time.perf_counter() - tic, 1),
                    t_solve=round(t_solve, 1)))
  # backtracking (sequential), as in wvcp
  g_now = cost(metric_Q(task), task.x_goal, XS[-1][-1], task)
  for back in range(2, min(A.backtrack, K) + 1):
    if g_now <= TOL: break
    b = int(bounds[K - back]); xall = np.concatenate(XS); uall = np.concatenate(US)
    xb, ub = solve_to(task, xall[b], task.x_goal, N - b, 0.0, W_.split, log)
    gb = cost(metric_Q(task), task.x_goal, xb[-1], task)
    log.append(dict(backtrack=back, goal=gb))
    if gb < g_now: XS, US, g_now = [xall[:b + 1], xb[1:]], [uall[:b], ub], gb
  return np.concatenate(XS), np.concatenate(US), K, W, sweeps


def main():
  if ':' in A.seeds:
    a, b = map(int, A.seeds.split(':')); SEEDS = range(a, b)
  else:
    SEEDS = [int(s) for s in A.seeds.split(',')]
  for seed in SEEDS:
    task = make_task(A.task, seed); log = []
    tic = time.perf_counter()
    xs, us, K, W, sweeps = plan(task, log)
    t = time.perf_counter() - tic
    xt, _ = true_roll(task, task.x_0, us)
    g = cost(metric_Q(task), task.x_goal, xt[-1], task)
    row = dict(task=A.task, label=A.label, seed=seed, K=K, W=W, N=task.horizon, true_goal=g,
               true_ok=g < 0.01, stitch_err=float(np.abs(xt - xs).max()), sweeps=sweeps, time=t,
               windows=log, cfg=dict(vars(A)))
    if A.save:
      os.makedirs(A.save, exist_ok=True)
      np.savez(f'{A.save}/{A.label}_{A.task}_{seed}.npz', xs=xt, us=us, cfs=np.zeros((task.horizon, 0)), mult=0.0)
    print(json.dumps(row), flush=True)
    with open(A.out, 'a') as f: f.write(json.dumps(row) + '\n')


if __name__ == '__main__':
  main()
