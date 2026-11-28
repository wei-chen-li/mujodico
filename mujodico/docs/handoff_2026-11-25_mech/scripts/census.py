"""Census of the discovery phase (dumps of lfddp_v_dump.py): what does the lifted-IP exploration hand to LFDDP?
Per seed, from the 'ddp0' record (smoothed-law simulation of the hand-off controls) and the last IP iterate:
  gL, gR   smallest pad gap of the left / right jaw over the stages (mm), and at the stage where max(gL, gR) is smallest
  opp      opposition of the two jaws' closest contact normals at that stage: -nL.nR (1 = opposed, -1 = same direction)
  class    FAR (no pad within T mm) | ONE (one jaw within T, the other not) | SAME (both within T, opp < 0.3)
           | STRAD (both within T, opp >= 0.3)        T = 6 mm
  r14      best true metric after the DDP iterations that the census ran
usage: census.py <dir> <prefix> <Task> [seeds a:b]"""
import sys, os, pickle, json
import numpy as np
import mechlib as M

D, pre, name = sys.argv[1:4]
a_, b_ = (int(v) for v in (sys.argv[4] if len(sys.argv) > 4 else '0:20').split(':'))
T_MM = 6.0
out = []
for seed in range(a_, b_):
  p = os.path.join(D, f'{pre}_{name}_{seed}.pkl')
  if not os.path.exists(p): p = os.path.join(D, f'{pre}_{seed}.pkl')
  if not os.path.exists(p): continue
  recs = pickle.load(open(p, 'rb'))
  t = M.T.TASKS[name](seed); m = t.model; nu = m.nu
  k = M.setup(t)
  PL = [i for i, (g1, g2) in enumerate(k['names']) if g1 in ('pad0', 'pad1')]
  PR = [i for i, (g1, g2) in enumerate(k['names']) if g1 in ('padr0', 'padr1')]
  ipr = [r for r in recs if r['kind'] == 'ip']; d0 = [r for r in recs if r['kind'] == 'ddp0']
  ros = [float(r['r_inc']) for r in recs if r['kind'] == 'ro']
  def cls(X):
    dist, frame, _ = M.kin(t, X)
    gl = dist[:, PL]; gr = dist[:, PR]
    il = gl.argmin(1); ir = gr.argmin(1)
    gL = gl.min(1); gR = gr.min(1)
    ks = int(np.argmin(np.maximum(gL, gR)))
    nL = frame[ks, PL[il[ks]], 0]; nR = frame[ks, PR[ir[ks]], 0]
    # horizontal opposition of the two normals
    opp = -float(nL @ nR)
    g1, g2 = 1e3 * gL[ks], 1e3 * gR[ks]
    if min(1e3 * gL.min(), 1e3 * gR.min()) > T_MM: c = 'FAR'
    elif max(g1, g2) > T_MM: c = 'ONE'
    elif opp < 0.3: c = 'SAME'
    else: c = 'STRAD'
    return c, round(g1, 1), round(g2, 1), round(opp, 2), ks, round(1e3 * gL.min(), 1), round(1e3 * gR.min(), 1)
  row = dict(seed=seed, n_ip=int(ipr[-1]['it']) if ipr else 0)
  if d0:
    c = cls(d0[0]['X']); row.update(cls=c[0], gL=c[1], gR=c[2], opp=c[3], k=c[4], gLmin=c[5], gRmin=c[6], r0=round(float(d0[0]['r']), 4))
  first = []
  for r_ in ipr:
    if first and int(r_['it']) <= int(first[-1]['it']): break
    first.append(r_)
  ipr = first
  if ipr:
    c = cls(ipr[-1]['X']); row.update(ip_cls=c[0], ip_gL=c[1], ip_gR=c[2], ip_opp=c[3])
    cs = [cls(r_['X'])[0] for r_ in ipr]
    row['ip_first_strad'] = next((int(r_['it']) for r_, c_ in zip(ipr, cs) if c_ == 'STRAD'), None)
    row['ip_r_last'] = round(float(ipr[-1]['r']), 4)
  row['r_ddp'] = round(min(ros), 4) if ros else None
  out.append(row); print(json.dumps(row), flush=True)
import collections
print(name, pre, 'hand-off classes:', dict(collections.Counter(r.get('cls') for r in out)),
      '| last IP iterate:', dict(collections.Counter(r.get('ip_cls') for r in out)))
json.dump(out, open(os.path.join(D, f'census_{pre}_{name}.json'), 'w'))
