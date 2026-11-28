"""Offline replay of early-abort rules for LPEC re-solves (speed-up study, 2026-11-25).
Rows must carry lpec[i]['hist'] = [(n_its, seconds, round incumbent r), ...] and r_round0 (lfddp_v_bench.py >= 2026-11-25).
Reference of a round = best metric before it (r_round0, then min over earlier rounds' goals); accepted = goal < (1 - tau) ref.
A rule aborts a round at the first history point where it fires and the round is not yet tau-better than its reference.
Reports per rule: accepted rounds kept / total, rounds aborted, LPEC re-solve seconds saved (sum over rounds of
t_end - t_abort; concurrent rounds counted separately), share of total run time.
usage: replay_abort.py <rows.jsonl> [...]"""
import sys, json
import numpy as np
TAU = 0.05


def rounds(rows):
  out = []
  for r in rows:
    lp = r.get('lpec') or []
    if not lp or 'r_round0' not in r:
      continue
    ref = r['r_round0']; i = 0
    while i < len(lp):
      grp = [lp[i]]
      while i + len(grp) < len(lp) and lp[i + len(grp)].get('parallel', 1) > 1 and lp[i].get('parallel', 1) > 1 and len(grp) < lp[i]['parallel']:
        grp.append(lp[i + len(grp)])
      for e in grp:
        if e.get('hist') and e.get('goal') is not None:
          out.append(dict(ref=ref, hist=np.array(e['hist'], float), acc=bool(e.get('accepted')), goal=e['goal'], run=(r['label'], r['seed']),
                          t_run=r['time']))
      gs = [e['goal'] for e in grp if e.get('goal') is not None]
      if gs:
        ref = min(ref, min(gs))
      i += len(grp)
  return out


def fixed(N):
  def f(h, ref):
    for n, t, rr in h:
      if n >= N and rr >= (1 - TAU) * ref:
        return t
      if rr < (1 - TAU) * ref:
        return None
    return None
  return f, f'fixed its>={N}'


def rate(N0, W):
  def f(h, ref):
    for k, (n, t, rr) in enumerate(h):
      if rr < (1 - TAU) * ref:
        return None
      if n < N0:
        continue
      old = [x for x in h[:k] if x[0] <= n - W]
      if old and (old[-1][2] - rr) < TAU * old[-1][2]:
        return t
    return None
  return f, f'rate N0={N0} W={W}'


def time_rule(T0, W):
  def f(h, ref):
    for k, (n, t, rr) in enumerate(h):
      if rr < (1 - TAU) * ref:
        return None
      if t < T0:
        continue
      old = [x for x in h[:k] if x[1] <= t - W]
      if old and (old[-1][2] - rr) < TAU * old[-1][2]:
        return t
    return None
  return f, f'time T0={T0}s W={W}s'


def ratio_rule(N0, q):   # abort if, past N0 its, the round's incumbent is still above q x its reference
  def f(h, ref):
    for n, t, rr in h:
      if rr < (1 - TAU) * ref:
        return None
      if n >= N0 and rr > q * ref:
        return t
    return None
  return f, f'ratio N0={N0} r>{q}ref'


if __name__ == '__main__':
  rows = {}
  for fn in sys.argv[1:]:
    for l in open(fn):
      if l.startswith('{'):
        r = json.loads(l); rows[(r['task'], r['label'], r['seed'])] = r
  R = rounds(list(rows.values()))
  nacc = sum(x['acc'] for x in R)
  t_all = sum({x['run']: x['t_run'] for x in R}.values())
  t_rounds = sum(x['hist'][-1, 1] for x in R)
  t_rej = sum(x['hist'][-1, 1] for x in R if not x['acc'])
  print(f'{len(R)} rounds with histories ({nacc} accepted) in {len({x["run"] for x in R})} runs; re-solve seconds {t_rounds:.0f} '
        f'({100 * t_rounds / t_all:.0f}% of run time), rejected {t_rej:.0f} ({100 * t_rej / t_all:.0f}%)')
  acc_n = [x['hist'][np.argmax(x['hist'][:, 2] < (1 - TAU) * x['ref']), 0] for x in R if x['acc']]
  acc_t = [x['hist'][np.argmax(x['hist'][:, 2] < (1 - TAU) * x['ref']), 1] for x in R if x['acc']]
  if acc_n:
    print(f'accepted rounds become tau-better after its: median {np.median(acc_n):.0f}, max {np.max(acc_n):.0f}; seconds median {np.median(acc_t):.0f}, max {np.max(acc_t):.0f}')
  rules = [fixed(N) for N in (150, 300, 450, 600)] + [rate(N0, W) for N0 in (100, 200) for W in (100, 150, 250)] + \
          [time_rule(T0, W) for T0 in (60, 120) for W in (60, 120, 200)] + [ratio_rule(N0, q) for N0 in (100, 200, 300) for q in (1.0, 1.5)]
  print(f"{'rule':24s} {'acc kept':>9s} {'aborted':>8s} {'s saved':>8s} {'% run':>6s}")
  for f, name in rules:
    kept = 0; ab = 0; saved = 0.0
    for x in R:
      ta = f(x['hist'], x['ref'])
      if ta is None:
        kept += x['acc']; continue
      if x['acc']:
        continue   # an accepted round aborted = lost
      ab += 1; saved += x['hist'][-1, 1] - ta
    print(f'{name:24s} {kept:4d}/{nacc:<4d} {ab:8d} {saved:8.0f} {100 * saved / t_all:6.1f}')
