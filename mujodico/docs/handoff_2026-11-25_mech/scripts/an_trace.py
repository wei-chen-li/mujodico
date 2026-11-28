"""IP-trace diagnostic of the first exploration (2026-11-26, cube corners): reads <dir>/<label>_<seed>.pkl dumps written with
IP_TRACE=1 (ippas trace rows: it, mode, obj, inf_pr, inf_du, log10 mu, d_norm, delta_w, alpha_du, alpha_pr, type, ls) and the
an_slide.py profile (SLIDE_OUT json) of the same runs.  Per run: final IP status, restoration iterations, inertia
corrections (delta_w > 0), primal step sizes and line-search backtracks, split by slide phase of the 5-iteration block
(a converging / b apart / c corners / d closing / s stalled = after the last block in which the pad azimuth separation grew
by > 5 deg, if the run never straddles).  usage: an_trace.py <dir> <label> <slide.json>"""
import sys, os, pickle, json, collections
import numpy as np
D, lab, sj = sys.argv[1:4]
slide = {r['seed']: r for r in json.load(open(sj))}
TYPES = 'xfhFHwsSt?'
STAT = {0: 'continue', 1: 'success', 2: 'acceptable', 3: 'max_iter', 4: 'infeasible', 5: 'resto_failed', 6: 'step_error', 7: 'user_stop'}
agg = collections.defaultdict(list); rows = []
for seed, sr in sorted(slide.items()):
  p = os.path.join(D, f'{lab}_{seed}.pkl')
  if not os.path.exists(p): continue
  recs = [r for r in pickle.load(open(p, 'rb')) if r['kind'] == 'ip']
  first = []
  for r in recs:
    if first and int(r['it']) <= int(first[-1]['it']): break
    first.append(r)
  if 'tr' not in first[-1]: continue
  tr = np.asarray(first[-1]['tr']); st = int(first[-1].get('status', -1))
  prof = sr['prof']   # (it, dphi, cls, faceL, faceR, edge, gL, gR, opp_plan, fsum, fnet)
  it_conv = sr.get('it_conv'); it_strad = sr.get('it_strad')
  # last block where the azimuth separation still grew by > 5 deg (progress), for the 'stalled' tag
  last_prog = 0
  for q0, q1 in zip(prof[:-1], prof[1:]):
    if q1[1] - q0[1] > 5: last_prog = q1[0]
  def phase(it):
    if it_strad is not None and it > it_strad: return 'post'
    if it_conv is None or it < it_conv: return 'a'
    if it_strad is None and it > last_prog + 5: return 's'
    q = min(prof, key=lambda q: abs(q[0] - it))
    return 'b' if q[1] < 60 else ('c' if q[1] < 120 else 'd')
  by = collections.defaultdict(list)
  for row in tr:
    by[phase(int(row[0]))].append(row)
  out = dict(seed=seed, n=len(tr), status=STAT.get(st, st), strad=it_strad, last_cls=sr['last_cls'], resto=int((tr[:, 1] == 1).sum()),
             dw_pos=int((tr[:, 7] > 0).sum()), dw_max=float(tr[:, 7].max()), alpha_med=float(np.median(tr[:, 9])),
             ls_sum=int(tr[:, 11].sum()), mu_end=float(tr[-1, 5]), infdu_end=float(tr[-1, 4]), infpr_end=float(tr[-1, 3]),
             types=dict(collections.Counter(TYPES[int(t)] if 0 <= int(t) < len(TYPES) else '?' for t in tr[:, 10])))
  for ph, rs in by.items():
    rs = np.asarray(rs)
    out[ph] = dict(n=len(rs), alpha_med=round(float(np.median(rs[:, 9])), 3), alpha_lt01=round(float((rs[:, 9] < 0.1).mean()), 2),
                   dw_frac=round(float((rs[:, 7] > 0).mean()), 2), dw_med=float(np.median(rs[:, 7])), resto=int((rs[:, 1] == 1).sum()),
                   ls_mean=round(float(rs[:, 11].mean()), 2), dnorm_med=float(np.median(rs[:, 6])), infdu_med=float(np.median(rs[:, 4])))
    agg[ph].append(out[ph])
  rows.append(out)
  print(json.dumps(out), flush=True)
print(f'== {lab}: n runs {len(rows)}; final status {dict(collections.Counter(r["status"] for r in rows))}; '
      f'last class {dict(collections.Counter(r["last_cls"] for r in rows))}')
for ph in ('a', 'b', 'c', 'd', 's', 'post'):
  L = agg.get(ph)
  if not L: continue
  tot = sum(x['n'] for x in L)
  w = lambda k: sum(x[k] * x['n'] for x in L) / tot
  print(f'  phase {ph:4s}: its {tot:5d} | alpha_pr median (run-weighted) {w("alpha_med"):.3f}, share < 0.1 {w("alpha_lt01"):.2f} | '
        f'inertia corr. share {w("dw_frac"):.2f} | resto its {sum(x["resto"] for x in L)} | ls backtracks/it {w("ls_mean"):.2f} | '
        f'median |d| {np.median([x["dnorm_med"] for x in L]):.3g} | median inf_du {np.median([x["infdu_med"] for x in L]):.3g}')
json.dump(rows, open(os.path.join(D, f'trace_{lab}.json'), 'w'))
