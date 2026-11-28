"""C-1 slide profile (HANDOFF_curvature_and_patience.md 6): per first-exploration IP iterate of a dump, at the census stage
(argmin over stages of max(gL, gR)): pad gaps, pad azimuths around the object's vertical axis, the face each pad faces
(cube), distance to the nearest vertical edge, jaw openings, opposition of the TRUE and of the PLANNING normals, summed and
net horizontal pad normal force (planning normals).  Phases over the iterates:
  (a) converging   until both jaws are within 6 mm
  (b) apart        pads' azimuth separation < 60 deg
  (c) corners      60-120 deg
  (d) closing      >= 120 deg, until the first STRAD (census class)
usage: an_slide.py <dir> <prefix> <Task> <seeds a,b,c|a:b> <plan-mode: true|normal|ncyl> [--verbose]"""
import sys, os, pickle, json
import numpy as np
import mechlib as M

D, pre, name, sd, pmode = sys.argv[1:6]
verbose = '--verbose' in sys.argv
seeds = [int(v) for v in sd.split(',')] if ',' in sd else list(range(*(int(v) for v in sd.split(':'))))
T_MM = 6.0


def quat_R(q):
  w, x, y, z = q
  return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                   [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                   [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


rows = []
for seed in seeds:
  p = os.path.join(D, f'{pre}_{seed}.pkl')
  if not os.path.exists(p):
    continue
  recs = pickle.load(open(p, 'rb'))
  t = M.T.TASKS[name](seed); m = t.model; nu = m.nu
  k = M.setup(t); names = k['names']
  PL = [i for i, (g1, g2) in enumerate(names) if g1 in ('pad0', 'pad1')]
  PR = [i for i, (g1, g2) in enumerate(names) if g1 in ('padr0', 'padr1')]
  sr = float(m.geom_size[m.geom('pad0').id, 0])
  gA = m.geom('cubeA' if 'apsule' not in name else 'capA').id; boxlike = int(m.geom_type[gA]) == 6
  h = m.geom_size[gA, :3]
  a = int(m.jnt_qposadr[m.joint('cubeA').id]); jl = int(m.jnt_qposadr[m.joint('jl').id]); jr = int(m.jnt_qposadr[m.joint('jr').id])
  ipr = []
  for r_ in recs:
    if r_['kind'] != 'ip':
      continue
    if ipr and int(r_['it']) <= int(ipr[-1]['it']):
      break
    ipr.append(r_)
  prof = []
  for r_ in ipr:
    X = np.asarray(r_['X']); C = np.asarray(r_['W'])[:, nu:]
    F = M.world_forces(t, X, C)
    dist, frame, pos = F['dist'], F['frame'], F['pos']
    gl = dist[:, PL]; gr = dist[:, PR]
    ks = int(np.argmin(np.maximum(gl.min(1), gr.min(1))))
    il = PL[int(gl[ks].argmin())]; ir = PR[int(gr[ks].argmin())]
    c = X[ks, a:a + 3]; R = quat_R(X[ks, a + 3:a + 7])
    out = dict(it=int(r_['it']), ks=ks, gL=1e3 * dist[ks, il], gR=1e3 * dist[ks, ir],
               openL=1e3 * X[ks, jl], openR=1e3 * X[ks, jr], opp_true=-float(frame[ks, il, 0] @ frame[ks, ir, 0]))
    nplan = []; az = []; face = []; edge = []; tang = []
    for i in (il, ir):
      n = frame[ks, i, 0]
      sp = pos[ks, i] - n * (sr + 0.5 * dist[ks, i])   # pad sphere centre (true normal, package collider)
      pl = R.T @ (sp - c)
      az.append(np.degrees(np.arctan2(pl[1], pl[0])))
      if boxlike:
        ax = int(np.argmax(np.abs(pl[:2]) / h[:2])); face.append(('+' if pl[ax] > 0 else '-') + 'xy'[ax])
        tang.append(1e3 * pl[1 - ax]); edge.append(1e3 * (h[1 - ax] - abs(pl[1 - ax])))
      if pmode == 'normal' and boxlike:
        core = h - h.min(); dv = pl - np.clip(pl, -core, core); nl = dv / max(np.linalg.norm(dv), 1e-12)
      elif pmode == 'ncyl' and boxlike:
        tl = -(R.T @ n); rad = np.array([pl[0], pl[1], 0.0]) / max(np.hypot(pl[0], pl[1]), 1e-12)
        w = 1.0 - tl[2] ** 2; nl = (1 - w) * tl + w * rad; nl /= np.linalg.norm(nl)
      else:
        nl = -(R.T @ n)
      nplan.append(R @ nl)                                # outward planning normal, world
    dphi = abs((az[0] - az[1] + 180) % 360 - 180)
    out.update(azL=az[0], azR=az[1], dphi=dphi, opp_plan=-float(nplan[0] @ nplan[1]))
    if boxlike:
      out.update(faceL=face[0], faceR=face[1], edgeL=edge[0], edgeR=edge[1], tL=tang[0], tR=tang[1])
    fn = F['fn'][ks]
    fL = fn[PL].sum(); fR = fn[PR].sum()
    net = fL * (-nplan[0]) + fR * (-nplan[1])               # force on the object pushes along -outward normal
    out.update(fsum=float(fL + fR), fnet=float(np.hypot(net[0], net[1])))
    near = max(out['gL'], out['gR']) <= T_MM
    out['cls'] = ('FAR' if min(out['gL'], out['gR']) > T_MM else 'ONE' if not near else
                  ('STRAD' if out['opp_true'] >= 0.3 else 'SAME'))
    prof.append(out)
  if not prof:
    continue
  it_a = next((q['it'] for q in prof if max(q['gL'], q['gR']) <= T_MM), None)
  it_s = next((q['it'] for q in prof if q['cls'] == 'STRAD'), None)
  ph = dict(a=0, b=0, c=0, d=0)
  prev = 0
  for q in prof:
    span = q['it'] - prev; prev = q['it']
    if it_s is not None and q['it'] > it_s:
      break
    if it_a is None or q['it'] < it_a:
      ph['a'] += span
    elif q['dphi'] < 60:
      ph['b'] += span
    elif q['dphi'] < 120:
      ph['c'] += span
    else:
      ph['d'] += span
  qa = next((q for q in prof if q['it'] == it_a), None)
  last = prof[-1]
  row = dict(seed=seed, n_ip=prof[-1]['it'], it_conv=it_a, it_strad=it_s, phases=ph,
             open_at_conv=None if qa is None else (round(qa['openL'], 1), round(qa['openR'], 1)),
             last_cls=last['cls'], last_dphi=round(last['dphi'], 1), last_opp_true=round(last['opp_true'], 2),
             last_opp_plan=round(last['opp_plan'], 2), last_faces=(last.get('faceL'), last.get('faceR')),
             last_edge_mm=None if not boxlike else (round(last['edgeL'], 1), round(last['edgeR'], 1)),
             max_fsum=round(max(q['fsum'] for q in prof), 3), push_frac_last=round(last['fnet'] / max(last['fsum'], 1e-9), 2))
  if qa is not None and boxlike:   # 2026-11-26: where the pads arrive (first iterate with both jaws within T_MM)
    row.update(conv_faces=(qa['faceL'], qa['faceR']), conv_t=(round(qa['tL'], 1), round(qa['tR'], 1)),
               conv_edge=(round(qa['edgeL'], 1), round(qa['edgeR'], 1)), conv_dphi=round(qa['dphi'], 1), conv_az=(round(qa['azL'], 1), round(qa['azR'], 1)))
  row['prof'] = [(q['it'], round(q['dphi'], 1), q['cls'], q.get('faceL'), q.get('faceR'), None if not boxlike else (round(q['edgeL'], 1), round(q['edgeR'], 1)),
                  round(q['gL'], 1), round(q['gR'], 1), round(q['opp_plan'], 2), round(q['fsum'], 3), round(q['fnet'], 3)) for q in prof]
  rows.append(row)
  print(json.dumps({k_: v_ for k_, v_ in row.items() if k_ != 'prof'}), flush=True)
  if verbose:
    for q in prof:
      print('   it %3d k%2d gL %5.1f gR %5.1f open %4.1f %4.1f az %6.1f %6.1f dphi %5.1f opp t/p %5.2f %5.2f %s %s edge %s f %.3f net %.3f %s' % (
          q['it'], q['ks'], q['gL'], q['gR'], q['openL'], q['openR'], q['azL'], q['azR'], q['dphi'], q['opp_true'], q['opp_plan'],
          q.get('faceL', ''), q.get('faceR', ''), '' if not boxlike else '%.1f/%.1f' % (q['edgeL'], q['edgeR']), q['fsum'], q['fnet'], q['cls']))
if os.environ.get('SLIDE_OUT'):
  json.dump(rows, open(os.environ['SLIDE_OUT'], 'w'))
# summary
st = [r for r in rows if r['it_strad'] is not None]
print(f'{name} {pre}: n {len(rows)}, reached STRAD {len(st)}')
if st:
  ab = [(r['phases']['a'] + r['phases']['b']) / max(r['it_strad'], 1) for r in st]
  print('  straddling seeds: median it to STRAD', np.median([r['it_strad'] for r in st]),
        '| median share (a)+(b) of its to STRAD %.2f' % np.median(ab),
        '| phases (median a/b/c/d):', [float(np.median([r['phases'][p_] for r in st])) for p_ in 'abcd'])
op = [r['open_at_conv'] for r in rows if r['open_at_conv']]
if op:
  print('  jaw openings at convergence (mm, median L/R):', np.median([o[0] for o in op]), np.median([o[1] for o in op]))
same = [r for r in rows if r['last_cls'] == 'SAME']
if same and same[0]['last_edge_mm'] is not None:
  print('  SAME at the end:', len(same), '| pads within 8 mm of a vertical edge (both / any):',
        sum(max(r['last_edge_mm']) <= 8 for r in same), '/', sum(min(r['last_edge_mm']) <= 8 for r in same),
        '| faces', [r['last_faces'] for r in same])
