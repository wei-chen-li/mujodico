"""SPOT (Kang, Liu, Yang, "Global Contact-Rich Planning with Sparsity-Rich Semidefinite Relaxations", RSS 2025).

Official implementation: github.com/ComputationalRobotics/SPOT @ fa76c71 (cloned to EXT/SPOT, pybind module built in
EXT/SPOT/SPOT/PYTHON/build; MOSEK 11.2.9 + pybind11 in EXT/pydeps_spot).  Pipeline per seed, as in the official
Python examples (Python-examples/pushBox_Python.py, pushT_Python.py) + their IPOPT refinement step
(MATLAB-examples/Push*_tssos.jl: TSSOS.local_solution(startpoint = extracted solution)):

  1. POP: their push-box / push-T polynomial model (quasi-static, viscous slider, frictionless point pusher, one face
     mode per step), their objective, scaling, bounds and hand-made cliques; the instance (initial pose) and the
     geometry / force / rotation constants are set to ours (see GEOMETRY below and NOTES_spot.md).
  2. Relaxation: CSTSS_pybind (their C++ conversion) -> MOSEK; kappa 2, SOS, cs_mode MD + their cliques, ts NON.
  3. Extraction: robust_extract_CS, ordered_extract_CS, naive_extract (all three, as in the examples).
  4. Refinement: IPOPT (casadi) on the same cleaned POP from each extracted point (stand-in for TSSOS.local_solution,
     which is Julia/JuMP+Ipopt on the same polynomials); the lowest-objective converged refinement is the plan.
  5. Transfer to MuJoCo: closed-loop body-frame tracker of xfer_pusht.py (deadbeat on the planned body-frame pusher
     point on the simulated slider + force feedforward F/kv; face changes and the approach routed around the inflated
     slider), run under the honest true law and recorded as open-loop us[H, 2].

opts: N (30), dt (0.1), kappa (2), refine (1), extract ('best' | 'robust' | 'ordered' | 'naive'), v_route (0.4),
      Fmax (umax/3 = 1/6 m/s), ipopt_iter (3000), threads (MOSEK num_threads, 8), log (path for MOSEK/IPOPT logs; default BL/logs/spot_<task>.log).
"""
import contextlib
import io
import os
import sys
import time

import numpy as np

EXT = '/storage/ice1/5/3/gchou3/ext_baselines'
for _p in (os.path.join(EXT, 'pydeps_spot'), os.path.join(EXT, 'SPOT')):
  if _p not in sys.path:
    sys.path.insert(0, _p)
os.environ.setdefault('MOSEKLM_LICENSE_FILE', os.path.expanduser('~/mosek/mosek.lic'))

_HERE = os.path.dirname(os.path.abspath(__file__))
BL = os.path.abspath(os.path.join(_HERE, '..', '..'))
POP_SCRIPTS = os.path.abspath(os.path.join(BL, '..', 'handoff_2026-12-01_pop', 'scripts'))

# ---------------------------------------------------------------------------------------------------------------------
# Our dynamics -> SPOT's constants.  Slider: slide x/y damping 20, hinge damping 0.4 (about the body origin = joint);
# no ground friction.  Quasi-static: ds_world = dt * F_true / 20, dyaw = dt * tau_true / 0.4.  With SPOT's force
# variable in velocity units F = F_true / 20: ds = dt * R F (exactly SPOT's translation law) and
# sin(dyaw) = dt * (p x F) * 20 / 0.4 = dt / (c r) * (p x F) with c r = 0.02.
# Pusher: velocity servo kv 10, |u| <= 0.5 per axis; steady pushing kv (u - v) = F_true, v = F_true / 20 -> v <= u / 3,
# so |F| <= 0.5 / 3 per axis (F_max).  Pusher = sphere r 0.03: contacts written for the pusher CENTRE on the slider
# inflated by r (frictionless: p x F is unchanged by the offset along the normal).
DAMP_XY, DAMP_TH, KV, UMAX, R_P = 20.0, 0.4, 10.0, 0.5, 0.03
CR = DAMP_TH / DAMP_XY


# ============================== POP construction (adapted copies of the official example functions) ================
def _get_id(prefix, k, N, nmodes):
  base = {'rc': 0, 'rs': 1, 'sx': 2, 'sy': 3}
  if prefix in base:
    return base[prefix] * (N + 1) + k + 1
  order = ['fc', 'fs', 'px', 'py', 'Fx', 'Fy'] + [f'lam{i}' for i in range(1, nmodes + 1)]
  return (order.index(prefix) + 4) * N + 4 + k


class Geometry:
  """Face list in the body frame for the pusher CENTRE: (axis, offset, lo, hi, push_sign).  axis 'y': the pusher is at
  py = offset, px in [lo, hi]; push_sign s: s * F_axis >= 0 (official sign convention per face)."""

  def __init__(self, kind):
    self.kind = kind
    if kind == 'box':
      a, b, eta = 0.15, 0.08, 0.99                    # our box half sizes; their eta (relative face extent)
      self.a, self.b, self.eta = a, b, eta
      # official order: lam1 top (py=b), lam2 right (px=a), lam3 bottom (py=-b), lam4 left (px=-a)
      self.faces = [('y', b + R_P, -a * eta, a * eta, -1), ('x', a + R_P, -b * eta, b * eta, -1),
                    ('y', -b - R_P, -a * eta, a * eta, +1), ('x', -a - R_P, -b * eta, b * eta, +1)]
      self.r = float(np.hypot(a, b))                   # their r = sqrt(a^2 + b^2)
      self.px_max, self.py_max = a + R_P, b + R_P
      self.boxes = [((0.0, 0.0), (a, b))]
    else:
      l, dc, eta = 0.06, 2.5, 0.01                     # our T (bar 0.24 x 0.06 at y 0.03..0.09, stem 0.06 x 0.18)
      x1, x2, x3, x4 = -2 * l, -0.5 * l, 0.5 * l, 2 * l
      y1, y2, y3 = -dc * l, (3 - dc) * l, (4 - dc) * l
      self.l, self.dc, self.eta = l, dc, eta
      r = R_P
      # official order lam1..lam8 (pushT_Python.py get_eq_dyn / get_ineq_dyn), pusher-centre offsets and the concave
      # corners under the bar shrunk by r (the sphere cannot enter them)
      self.faces = [('y', y3 + r, x1 + eta, x4 - eta, -1),    # 1 top of bar,           -Fy >= 0
                    ('x', x4 + r, y2 + eta, y3 - eta, -1),    # 2 right end,            -Fx >= 0
                    ('y', y2 - r, x3 + r, x4 - eta, +1),      # 3 under right bar,       Fy >= 0
                    ('x', x3 + r, y1 + eta, y2 - r, -1),      # 4 right side of stem,   -Fx >= 0
                    ('y', y1 - r, x2 + eta, x3 - eta, +1),    # 5 stem bottom,           Fy >= 0
                    ('x', x2 - r, y1 + eta, y2 - r, +1),      # 6 left side of stem,     Fx >= 0
                    ('y', y2 - r, x1 + eta, x2 - r, +1),      # 7 under left bar,        Fy >= 0
                    ('x', x1 - r, y2 + eta, y3 - eta, +1)]    # 8 left end,              Fx >= 0
      self.r = l * max(np.sqrt(dc ** 2 + 0.5 ** 2), np.sqrt((4 - dc) ** 2 + 2 ** 2))   # their r formula
      self.px_max = x4 + r
      self.py_max = max(abs(y1 - r), y3 + r)
      self.boxes = [((0.0, 0.06), (0.12, 0.03)), ((0.0, -0.06), (0.03, 0.09))]
    self.c = CR / self.r                                 # so that dt / (c r) = dt * 50
    self.nmodes = len(self.faces)


def build_pop(geo, th0, sx0, sy0, N=30, dt=0.1, F_max=1 / 6, kappa=2):
  from SPOT.PYTHON.numpoly import NumPolySystem
  nm = geo.nmodes
  s_max, fc_min = 0.6, 0.7
  px_max, py_max = geo.px_max, geo.py_max
  if geo.kind == 'box':   # pushBox_Python.py
    F_coeff, cont_coeff, sum_form = 1.0, 0.0, False
  else:                   # pushT_Python.py
    F_coeff, cont_coeff, sum_form = 0.5, 0.2, True
  th_coeff = s_coeff = 1.0
  final_penalty = 10.0
  n = (4 + 6 + nm) * N + 4
  ps = NumPolySystem(n_vars=n)
  gid = lambda p, k: _get_id(p, k, N, nm)
  v = lambda p, k: ps.var(gid(p, k) - 1)

  # initial state (get_eq_init)
  eq_mask = [1, 1, 1, 1, 0]   # official eq_mask: 0 = redundant equality, dropped for the local solver
  for e in [v('rc', 0) - np.cos(th0), v('rs', 0) - np.sin(th0), v('sx', 0) * s_max - sx0, v('sy', 0) * s_max - sy0,
            v('rc', 0) ** 2 + v('rs', 0) ** 2 - 1]:
    ps.add_eq(e)
  for k in range(1, N + 1):
    rc0, rs0, rc1, rs1 = v('rc', k - 1), v('rs', k - 1), v('rc', k), v('rs', k)
    sx0_, sy0_, sx1, sy1 = v('sx', k - 1) * s_max, v('sy', k - 1) * s_max, v('sx', k) * s_max, v('sy', k) * s_max
    fc, fs = v('fc', k), v('fs', k)
    px, py = v('px', k) * px_max, v('py', k) * py_max
    Fx, Fy = v('Fx', k) * F_max, v('Fy', k) * F_max
    lam = [v(f'lam{i}', k) for i in range(1, nm + 1)]
    # get_eq_dyn
    eqs = [sx1 - sx0_ - dt * (rc0 * Fx - rs0 * Fy),
           sy1 - sy0_ - dt * (rs0 * Fx + rc0 * Fy),
           fs - dt / (geo.c * geo.r) * (-py * Fx + px * Fy),
           rc1 - (rc0 * fc - rs0 * fs),
           rs1 - (rs0 * fc + rc0 * fs),
           rc1 ** 2 + rs1 ** 2 - 1,
           fc ** 2 + fs ** 2 - 1]
    eqs += [L * (1 - L) for L in lam]
    sq = 0
    for L in lam:
      sq = sq + L ** 2
    eqs.append(sq - 1)
    pos = [L * ((py if ax == 'y' else px) - off) for L, (ax, off, lo, hi, sg) in zip(lam, geo.faces)]
    tan = [L * (Fx if ax == 'y' else Fy) for L, (ax, off, lo, hi, sg) in zip(lam, geo.faces)]   # frictionless
    if sum_form:
      eqs += [sum(pos[1:], pos[0]), sum(tan[1:], tan[0])]
    elif geo.kind == 'box':   # pushBox: summed position, summed tangential force (as the example)
      eqs += [sum(pos[1:], pos[0]), sum(tan[1:], tan[0])]
    else:
      eqs += pos + tan
    eq_mask += [1, 1, 1, 1, 1, 0, 1] + [1] * (len(eqs) - 7)
    for e in eqs:
      ps.add_eq(e)
  for k in range(1, N + 1):
    px, py = v('px', k) * px_max, v('py', k) * py_max
    Fx, Fy = v('Fx', k) * F_max, v('Fy', k) * F_max
    lam = [v(f'lam{i}', k) for i in range(1, nm + 1)]
    ineq = [v('fc', k) - fc_min]
    lo_c = [L * ((px if ax == 'y' else py) - lo) for L, (ax, off, lo, hi, sg) in zip(lam, geo.faces)]
    hi_c = [L * (hi - (px if ax == 'y' else py)) for L, (ax, off, lo, hi, sg) in zip(lam, geo.faces)]
    fn = [L * sg * (Fy if ax == 'y' else Fx) for L, (ax, off, lo, hi, sg) in zip(lam, geo.faces)]
    if sum_form:
      ineq += [sum(lo_c[1:], lo_c[0]), sum(hi_c[1:], hi_c[0]), sum(fn[1:], fn[0])]
    else:   # pushBox get_ineq_dyn_split order: upper extents, lower extents, normal force signs
      ineq += hi_c + lo_c + fn
    for g in ineq:
      ps.add_ineq(g)
    if k == 1:
      ps.add_ineq(1 - v('sx', 0) ** 2)
      ps.add_ineq(1 - v('sy', 0) ** 2)
    for p in ('sx', 'sy', 'px', 'py', 'Fx', 'Fy'):
      ps.add_ineq(1 - v(p, k) ** 2)
  # objective (if_smart_loss = False branch; goal = our goal, origin with yaw 0)
  obj = 0
  for k in range(1, N + 1):
    st = th_coeff * ((v('rc', k) - 1) ** 2 + v('rs', k) ** 2) + s_coeff * (v('sx', k) ** 2 + v('sy', k) ** 2)
    Fq = F_coeff * (v('Fx', k) ** 2 + v('Fy', k) ** 2)
    if k < N:
      e = st + Fq
      if cont_coeff:
        e = e + cont_coeff * ((v('px', k + 1) - v('px', k)) ** 2 + (v('py', k + 1) - v('py', k)) ** 2)
    else:
      e = final_penalty * st + Fq
    obj = obj + e
  ps.set_obj(obj)
  ps.clean_all(tol=1e-14, if_scale=True, scale_obj=False)
  poly_data = ps.get_supp_rpt_data(kappa)
  # their hand-made cliques
  cliques = []
  for k in range(1, N + 1):
    cl = [gid('rc', k - 1), gid('rc', k), gid('rs', k - 1), gid('rs', k), gid('sx', k - 1), gid('sx', k),
          gid('sy', k - 1), gid('sy', k), gid('fc', k), gid('fs', k)]
    if k > 1 and abs(cont_coeff) > 1e-6:
      cl += [gid('px', k - 1), gid('px', k), gid('py', k - 1), gid('py', k)]
    else:
      cl += [gid('px', k), gid('py', k)]
    cl += [gid('Fx', k), gid('Fy', k)] + [gid(f'lam{i}', k) for i in range(1, nm + 1)]
    cliques.append(cl)
  # chain remap -> clique ranks for ordered extraction (get_remapped_ids)
  remap = np.zeros(n, int); idx = 1
  for k in range(N + 1):
    for p in ('rc', 'rs', 'sx', 'sy'):
      remap[gid(p, k) - 1] = idx; idx += 1
    if k > 0:
      for p in ['fc', 'fs', 'px', 'py', 'Fx', 'Fy'] + [f'lam{i}' for i in range(1, nm + 1)]:
        remap[gid(p, k) - 1] = idx; idx += 1
  meta = dict(n=n, N=N, dt=dt, s_max=s_max, px_max=px_max, py_max=py_max, F_max=F_max, gid=gid, remap=remap,
              F_coeff=F_coeff, cont_coeff=cont_coeff, sum_form=sum_form, eq_mask=np.asarray(eq_mask, bool))
  return poly_data, cliques, meta


def relax_and_extract(poly_data, cliques, meta, kappa=2, seed=0, log=None, threads=8):
  from SPOT.PYTHON.CSTSS_pybind import CSTSS_pybind
  from SPOT.PYTHON.naive_extract import naive_extract
  from SPOT.PYTHON.robust_extract_CS import robust_extract_CS, ordered_extract_CS
  params = dict(relax_mode='SOS', cs_mode='MD', ts_mode='NON', ts_mom_mode='NON', ts_eq_mode='NON', if_solve=True,
                cliques=cliques)
  n = meta['n']
  t0 = time.perf_counter()
  buf = io.StringIO()
  import mosek
  if threads and not getattr(mosek.Task, '_spot_thr', None):   # cap MOSEK threads (shared node); their code untouched
    _opt = mosek.Task.optimize
    def _optimize(self, *a, **k):
      self.putintparam(mosek.iparam.num_threads, int(mosek.Task._spot_thr))
      return _opt(self, *a, **k)
    mosek.Task.optimize = _optimize
  mosek.Task._spot_thr = threads
  with contextlib.redirect_stdout(buf):
    result, res, _, aux = CSTSS_pybind(poly_data, kappa, n, params)
  t_relax = time.perf_counter() - t0
  if log:
    with open(log, 'a') as f:
      f.write(buf.getvalue()[-20000:])
  Xs = [-S for S in res['Sopt']]
  ts_info, cl_aux, mon_rpt = aux['ts_info'], aux['cliques'], aux['mon_rpt']
  mom_mat_rpt = []
  for i in range(len(cl_aux)):
    for j in range(len(ts_info[i])):
      rpt = mon_rpt[i][ts_info[i][j], :]
      mom_mat_rpt.append(np.hstack([np.zeros_like(rpt), rpt]))
  aver = [np.mean([meta['remap'][i - 1] for i in c]) for c in cl_aux]
  rank = np.argsort(aver)
  t1 = time.perf_counter()
  np.random.seed(seed)   # robust extraction draws a random combination
  ext = {}
  with contextlib.redirect_stdout(io.StringIO()), np.errstate(all='ignore'):
    import warnings
    with warnings.catch_warnings():
      warnings.simplefilter('ignore')
      ext['robust'] = robust_extract_CS(Xs, mom_mat_rpt, n, 1e-2)[0]
      ext['ordered'] = ordered_extract_CS(Xs, mom_mat_rpt, n, 1e-2, rank)[0]
      ext['naive'] = naive_extract(Xs, mon_rpt, ts_info, n)[0]
  t_ext = time.perf_counter() - t1
  sol = buf.getvalue()
  status = 'OPTIMAL' if 'Solution status : OPTIMAL' in sol else ('UNKNOWN' if 'UNKNOWN' in sol else 'other')
  return dict(lb=float(result), ext=ext, t_relax=t_relax, t_extract=t_ext, mosek_s=float(aux.get('mosek_time', 0)),
              status=status, max_clique=int(max(len(c) for c in cl_aux)), n_cliques=len(cl_aux))


# ============================== polynomial evaluation + IPOPT refinement =============================================
def _poly_casadi(rpt, coef, x):
  import casadi as ca
  out = 0
  for row, c in zip(np.asarray(rpt), np.asarray(coef)):
    t = c
    for i in row:
      if i > 0:
        t = t * x[int(i) - 1]
    out = out + t
  return out


def _poly_np(rpt, coef, x):
  rpt = np.asarray(rpt).astype(int); val = np.asarray(coef, float).copy()
  for col in range(rpt.shape[1]):
    m = rpt[:, col] > 0
    val[m] *= x[rpt[m, col] - 1]
  return float(val.sum())


class Refiner:
  """IPOPT on the cleaned POP (objective f, g >= 0, h = 0) -- stand-in for TSSOS.local_solution."""

  def __init__(self, poly_data, n, max_iter=3000, eq_mask=None):
    import casadi as ca
    if eq_mask is not None:   # as the official MATLAB scripts: 'mask the redundant equality constraints for local solvers'
      poly_data = dict(poly_data)
      poly_data['supp_rpt_h'] = [r for r, m in zip(poly_data['supp_rpt_h'], eq_mask) if m]
      poly_data['coeff_h'] = [c for c, m in zip(poly_data['coeff_h'], eq_mask) if m]
    x = ca.SX.sym('x', n)
    f = _poly_casadi(poly_data['supp_rpt_f'], poly_data['coeff_f'], x)
    g = [_poly_casadi(r, c, x) for r, c in zip(poly_data['supp_rpt_g'], poly_data['coeff_g'])]
    h = [_poly_casadi(r, c, x) for r, c in zip(poly_data['supp_rpt_h'], poly_data['coeff_h'])]
    self.ng, self.nh = len(g), len(h)
    nlp = dict(x=x, f=f, g=ca.vertcat(*(g + h)))
    self.solver = ca.nlpsol('spot_refine', 'ipopt', nlp, dict(
        ipopt=dict(max_iter=max_iter, print_level=0, sb='yes'), print_time=False))
    self.lbg = np.r_[np.zeros(self.ng), np.zeros(self.nh)]
    self.ubg = np.r_[np.full(self.ng, np.inf), np.zeros(self.nh)]
    self.pd = poly_data

  def viol(self, xv):
    g = [_poly_np(r, c, xv) for r, c in zip(self.pd['supp_rpt_g'], self.pd['coeff_g'])]
    h = [_poly_np(r, c, xv) for r, c in zip(self.pd['supp_rpt_h'], self.pd['coeff_h'])]
    return float(max(max(0.0, -min(g)), max(abs(np.asarray(h)))))

  def obj(self, xv):
    return _poly_np(self.pd['supp_rpt_f'], self.pd['coeff_f'], xv)

  def __call__(self, x0):
    r = self.solver(x0=x0, lbg=self.lbg, ubg=self.ubg)
    st = self.solver.stats()
    xv = np.asarray(r['x']).ravel()
    return xv, dict(status=st['return_status'], success=bool(st['success']), iters=int(st['iter_count']),
                    obj=float(r['f']), viol=self.viol(xv))


def decode(xv, geo, meta):
  N, gid = meta['N'], meta['gid']
  g = lambda p, k: xv[gid(p, k) - 1]
  rc = np.array([g('rc', k) for k in range(N + 1)]); rs = np.array([g('rs', k) for k in range(N + 1)])
  sx = np.array([g('sx', k) for k in range(N + 1)]) * meta['s_max']
  sy = np.array([g('sy', k) for k in range(N + 1)]) * meta['s_max']
  th = np.unwrap(np.arctan2(rs, rc))
  P = np.array([[g('px', k) * meta['px_max'], g('py', k) * meta['py_max']] for k in range(1, N + 1)])
  F = np.array([[g('Fx', k) * meta['F_max'], g('Fy', k) * meta['F_max']] for k in range(1, N + 1)])
  L = np.array([[g(f'lam{i}', k) for i in range(1, geo.nmodes + 1)] for k in range(1, N + 1)])
  return dict(pose=np.c_[sx, sy, th], p=P, F=F, lam=L, modes=L.argmax(1))


# ============================== transfer (xfer_pusht.py tracker, geometry-generic) ===================================
class Shape:
  def __init__(self, geo):
    self.boxes = geo.boxes; self.kind = geo.kind

  def sd(self, q):
    q = np.asarray(q, float); out = None
    for c, h in self.boxes:
      d = np.abs(q - np.asarray(c)) - np.asarray(h)
      s = np.linalg.norm(np.maximum(d, 0), axis=-1) + np.minimum(d.max(-1), 0)
      out = s if out is None else np.minimum(out, s)
    return out

  def seg_ok(self, a, b, clr):
    n = max(2, int(np.linalg.norm(b - a) / 0.002) + 2)
    t = np.linspace(0, 1, n)[:, None]
    return bool((self.sd(a + t * (b - a)) >= clr).all())

  def nodes(self, m):
    d = R_P + m; out = []
    for (cx, cy), (hx, hy) in self.boxes:
      for sx in (-1, 1):
        for sy in (-1, 1):
          out.append(np.array([cx + sx * (hx + d), cy + sy * (hy + d)]))
    if self.kind == 't':
      for sx in (-1, 1):
        out.append(np.array([sx * (0.03 + d), 0.03 - d]))
    return [p for p in out if self.sd(p) >= R_P + 0.5 * m]

  def route(self, a, b, m=0.008):
    """xfer_pusht.route: shortest body-frame path a -> b around the slider inflated by r (visibility graph)."""
    import heapq
    clr = R_P - 1e-3
    if self.seg_ok(a, b, clr):
      return [a, b]
    V = [a, b] + self.nodes(m); n = len(V)
    dist = [np.inf] * n; prev = [-1] * n; dist[0] = 0.; pq = [(0., 0)]
    while pq:
      dd, i = heapq.heappop(pq)
      if dd > dist[i]:
        continue
      if i == 1:
        break
      for j in range(n):
        if j == i:
          continue
        w = np.linalg.norm(V[j] - V[i])
        if dd + w < dist[j] and self.seg_ok(V[i], V[j], clr):
          dist[j] = dd + w; prev[j] = i; heapq.heappush(pq, (dist[j], j))
    if not np.isfinite(dist[1]):
      return [a, b]
    path = [1]
    while path[-1] != 0:
      path.append(prev[path[-1]])
    return [V[i] for i in path[::-1]]


def _plen(P):
  return float(sum(np.linalg.norm(P[i + 1] - P[i]) for i in range(len(P) - 1)))


def schedule_spot(plan, shape, p_start_body, dt, v_route=0.4):
  """SPOT plan -> xfer_pusht segments (t0, t1, pose0, pose1, body polyline, body force [N]).  Step k pushes from the
  constant body point p_k with force F_k for dt; whenever p_k differs from the previous point (approach, face switch,
  slide along a face) the pusher first moves there along a routed path with the slider held at its step-start pose."""
  pose, P, F = plan['pose'], plan['p'], plan['F']
  segs = []; t = 0.; prev = np.asarray(p_start_body, float); n_route = 0
  for k in range(len(P)):
    pk = P[k]; p0 = tuple(pose[k]); p1 = tuple(pose[k + 1])
    if np.linalg.norm(pk - prev) > 1e-4:
      R = shape.route(prev, pk); L = _plen(R); n_route += len(R) > 2
      T = L / v_route
      if T > 1e-6:
        segs.append((t, t + T, p0, p0, R, np.zeros(2))); t += T
    segs.append((t, t + dt, p0, p1, [pk, pk], DAMP_XY * F[k])); t += dt
    prev = pk
  return segs, t, n_route


class SPOT:
  def __init__(self, task_name, opts):
    self.task_name = task_name
    self.kind = 't' if 'PushT' in task_name else 'box'
    if self.kind == 'box' and 'PushBox' not in task_name:
      raise ValueError(f'SPOT baseline implemented for PushBox2d / PushT2d* only, got {task_name}')
    self.geo = Geometry(self.kind)
    o = dict(opts)
    self.N = int(o.get('N', 30)); self.dt = float(o.get('dt', 0.1)); self.kappa = int(o.get('kappa', 2))
    self.refine = bool(int(o.get('refine', 1))); self.extract = o.get('extract', 'best')
    self.v_route = float(o.get('v_route', 0.4)); self.F_max = float(o.get('Fmax', UMAX / 3))
    self.ipopt_iter = int(o.get('ipopt_iter', 3000)); self.threads = int(o.get('threads', 8))
    self.log = o.get('log', os.path.join(BL, 'logs', f'spot_{task_name}.log'))
    self.law = None

  def solve(self, task, seed):
    if POP_SCRIPTS not in sys.path:
      sys.path.insert(0, POP_SCRIPTS)
    import xfer_pusht as XF
    x0 = np.asarray(task.x_0, float)
    sx0, sy0, th0 = x0[2], x0[3], x0[4]
    with open(self.log, 'a') as f:
      f.write(f'\n===== {self.task_name} seed {seed} x0 {x0[:5].tolist()} =====\n')
    t0 = time.perf_counter()
    pd, cl, meta = build_pop(self.geo, th0, sx0, sy0, self.N, self.dt, self.F_max, self.kappa)
    t_build = time.perf_counter() - t0
    rel = relax_and_extract(pd, cl, meta, self.kappa, seed, self.log, self.threads)
    lb = rel['lb']
    # refinement of each extraction
    t2 = time.perf_counter()
    ref = Refiner(pd, meta['n'], self.ipopt_iter, meta['eq_mask']) if self.refine else None
    cands = {}
    names = ['robust', 'ordered', 'naive'] if self.extract == 'best' else [self.extract]
    for nm in names:
      xe = rel['ext'][nm]
      c = dict(ext_obj=Refiner.obj(ref, xe) if ref else None, ext_viol=Refiner.viol(ref, xe) if ref else None)
      if ref:
        xr, st = ref(xe)
        c.update(ref_obj=st['obj'], ref_viol=st['viol'], ref_status=st['status'], ref_iters=st['iters'])
        c['x'] = xr
        c['ok'] = st['viol'] < 1e-5
      else:
        c['x'] = xe; c['ok'] = True; c['ref_obj'] = None
      cands[nm] = c
    t_ref = time.perf_counter() - t2
    ok = [nm for nm in names if cands[nm]['ok']]
    if ok:
      pick = min(ok, key=lambda nm: cands[nm]['ref_obj'] if cands[nm]['ref_obj'] is not None else 0.0)
    else:   # no feasible refinement: least violated
      pick = min(names, key=lambda nm: cands[nm].get('ref_viol', np.inf))
    xbest = cands[pick]['x']
    ub = cands[pick]['ref_obj']
    gap = abs(ub - lb) / (1 + abs(ub) + abs(lb)) if ub is not None else None
    plan = decode(xbest, self.geo, meta)
    # transfer
    t3 = time.perf_counter()
    if self.law is None:
      self.law = XF.TrueLaw(task)
    shape = Shape(self.geo)
    c, s = np.cos(th0), np.sin(th0)
    d = x0[0:2] - x0[2:4]
    p_start_body = np.array([c * d[0] + s * d[1], -s * d[0] + c * d[1]])
    segs, T_plan, n_route = schedule_spot(plan, shape, p_start_body, self.dt, self.v_route)
    H = int(task.horizon)
    us, xs, err = XF.track(self.law, task, segs, H=H, frame='body')
    t_xfer = time.perf_counter() - t3
    Q = np.asarray(getattr(task, 'metric_Q', task.Q)); e = xs[-1] - np.asarray(task.x_goal)
    pose_end = plan['pose'][-1]
    info = dict(
        lb=lb, ub=ub, gap=gap, pick=pick, relax_status=rel['status'],
        extractions={nm: {k: (float(vv) if isinstance(vv, (float, np.floating)) else vv) for k, vv in cc.items() if k != 'x'}
                     for nm, cc in cands.items()},
        modes=''.join(str(int(m) + 1) for m in plan['modes']),
        n_mode_switches=int((np.diff(plan['modes']) != 0).sum()),
        plan_end_pose=[float(v) for v in pose_end],
        plan_goal=float(5 * (pose_end[0] ** 2 + pose_end[1] ** 2) + Q[4, 4] * pose_end[2] ** 2),
        T_plan=float(T_plan), T_horizon=H * float(task.model.opt.timestep), n_route=int(n_route),
        track_rms=float(np.sqrt(np.nanmean(err ** 2))) if np.isfinite(err).any() else None,
        xfer_goal=float(e @ Q @ e),
        t_build=t_build, t_relax=rel['t_relax'], mosek_s=rel['mosek_s'], t_extract=rel['t_extract'],
        t_refine=t_ref, t_xfer=t_xfer, max_clique=rel['max_clique'], n_cliques=rel['n_cliques'],
        N=self.N, dt=self.dt, F_max=self.F_max)
    return dict(us=us, info=info)


def make(task_name, opts):
  return SPOT(task_name, opts)
