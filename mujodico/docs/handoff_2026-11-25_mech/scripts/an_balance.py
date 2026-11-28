"""P-A1 (HANDOFF_staged_exploration.md section 8.3): effort-vs-barrier balance of the Allegro thumb, offline from stored dumps.
No JAX, no solver: plain MuJoCo kinematics (mj_forward + mj_geomDistance) on the last iterate of the FIRST exploration.

Per seed: the largest thumb command (control offset from the start pose; u = W[:, :nu] is relative to task.u_offset = q0 and
the AllegroBarLift start fingers ARE q0, so u is the commanded joint offset from the start), the thumb tip <-> bar gap (min
over stages and at the last stage), the lever of that joint (perpendicular distance from its axis to the tip's nearest point
to the bar, at the min-gap stage), and the balance point of section 8.1:  R u* = mu / gap * lever  ->  u* = mu lever / (R gap).
Stage cost is (u - u_ref)^T R (u - u_ref) with u_ref = 0 (mujodico/examples/methods/util.py control_cost; no 1/2, no dt), so
the exact stationarity reads 2 R u = pull * lever; the handoff form (no 2) is the primary prediction, u*/2 is also reported.
Also prints the acquisition ratio a_i = mu / (R_i range_i^2) for every actuator of AllegroBarLift and GripperCubeLift.
usage (repo root): JAX_PLATFORMS=cpu .venv/bin/python mujodico/docs/handoff_2026-11-25_mech/scripts/an_balance.py [labels...]"""
import sys, os, pickle
os.environ['JAX_PLATFORMS'] = 'cpu'
H = 'mujodico/docs'
for d in ('handoff_2026-11-23_bench/scripts', 'handoff_2026-11-24_pace/scripts', 'handoff_2026-11-22/scripts',
          'handoff_2026-11-14/followup/scripts', 'handoff_2026-11-25_mech/scripts'):
  sys.path.insert(0, os.path.join(H, d))
import numpy as np, mujoco
import bench_tasks as T
import mech_tasks  # noqa
import tasks_tools_a as TA

MU = 1e-3
RES = f'{H}/handoff_2026-11-25_mech/results'
LABELS = sys.argv[1:] or ['ABa', 'ABs', 'ABq']
DIRS = {'ABa': 'al', 'ABs': 'rg', 'ABq': 'rg', 'EA1RF01': 'se', 'EA1RF001': 'se', 'FA1H': 'se'}
TH = ['tha0', 'tha1', 'tha2', 'tha3']


def first_exploration(recs):
  out = []
  for r in recs:
    if r['kind'] != 'ip' or (out and int(r['it']) <= int(out[-1]['it'])):
      break
    out.append(r)
  return out


def bar_pair_geoms(m, gbar):
  """thumb geoms that can touch the bar (contype/conaffinity rule or explicit pair)."""
  gs = []
  for g in range(m.ngeom):
    if not m.body(int(m.geom_bodyid[g])).name.startswith('th'):
      continue
    if (m.geom_contype[g] & m.geom_conaffinity[gbar]) or (m.geom_contype[gbar] & m.geom_conaffinity[g]):
      gs.append(g)
  for p in range(m.npair):
    a, b = int(m.pair_geom1[p]), int(m.pair_geom2[p])
    for g, o in ((a, b), (b, a)):
      if o == gbar and m.body(int(m.geom_bodyid[g])).name.startswith('th') and g not in gs:
        gs.append(g)
  return gs


def gaps(m, d, X, gbar, gth):
  N1 = X.shape[0]; dist = np.zeros(N1); pts = np.zeros((N1, 3)); nrm = np.zeros((N1, 3)); fromto = np.zeros(6)
  for k in range(N1):
    d.qpos[:] = X[k, :m.nq]; mujoco.mj_forward(m, d)
    best = np.inf
    for g in gth:
      dd = mujoco.mj_geomDistance(m, d, g, gbar, 0.5, fromto)
      if dd < best:
        best = dd; pts[k] = fromto[:3]; v = fromto[3:] - fromto[:3]; nrm[k] = v / max(np.linalg.norm(v), 1e-9)
    dist[k] = best
  return dist, pts, nrm


def bound_eq(R, lb, ub):
  """stationary command of R u^2 - mu log(u - lb) - mu log(ub - u) (the IP's log barrier on the control bounds, same mu),
  i.e. where the bound barrier alone puts an unneeded command; bisection on 2 R u - mu/(u-lb) + mu/(ub-u)."""
  e = 1e-12; a, b = lb + e, ub - e
  f = lambda u: 2 * R * u - MU / (u - lb) + MU / (ub - u)
  for _ in range(200):
    c = 0.5 * (a + b)
    if f(c) > 0: b = c
    else: a = c
  return 0.5 * (a + b)


def lever(m, d, X, k, p, n, jname):
  """perpendicular distance axis -> p, and the effective moment arm |a . (r x n)| of a pull along n (tip -> bar) at p."""
  d.qpos[:] = X[k, :m.nq]; mujoco.mj_forward(m, d)
  j = m.joint(jname).id; a = d.xaxis[j]; r = p - d.xanchor[j]
  return float(np.linalg.norm(np.cross(a, r))), float(abs(a @ np.cross(r, n)))


def main():
  t0 = T.TASKS['AllegroBarLift'](0); m = t0.model; d = mujoco.MjData(m)
  nu = m.nu; gbar = m.geom('bar').id; gth = bar_pair_geoms(m, gbar)
  ia = {m.actuator(i).name: i for i in range(nu)}
  thq = [int(m.jnt_qposadr[m.actuator_trnid[ia[a], 0]]) for a in TH]
  thj = [m.joint(int(m.actuator_trnid[ia[a], 0])).name for a in TH]
  Rth = np.diag(np.asarray(t0.R))[[ia[a] for a in TH]]
  fa = int(m.jnt_qposadr[m.joint('ffj0').id])
  try:
    qw = TA.pinch_fingers(m, 0.015, 0.015)          # witness pinch targets (absolute)
    wit = qw[[q - fa for q in thq]] - t0.x_0[thq]
  except Exception as e:
    wit = None; print('witness pinch unavailable', repr(e))
  print(f'mu {MU}; thumb contact geoms vs bar: {[m.geom(g).name or f"#{g}({m.body(int(m.geom_bodyid[g])).name})" for g in gth]}')
  print(f'thumb joints {thj}, R {Rth.tolist()} per rad^2 per stage (cost (u-u_ref)^T R (u-u_ref), u_ref = 0, N = {t0.HORIZON})')
  if wit is not None:
    print('witness pinch thumb offsets from start (rad):', np.round(wit, 2).tolist())
  print('control-bound barrier equilibrium per thumb joint (rad, offset from start; ctrlrange lb..ub):',
        [(thj[i], float(round(bound_eq(Rth[i], *(m.actuator_ctrlrange[ia[TH[i]]] + t0.u_offset[ia[TH[i]]] - t0.x_0[thq[i]])), 3)),
          np.round(m.actuator_ctrlrange[ia[TH[i]]] + t0.u_offset[ia[TH[i]]] - t0.x_0[thq[i]], 3).tolist()) for i in range(4)])
  print(f'{"run":8s} {"n_ip":>4s} {"jnt":>4s} {"u_max":>6s} {"u_end":>6s} {"all |u|max thj0-3":>22s} {"gap_min":>7s} {"gap_end":>7s} '
        f'{"lever":>6s} {"arm":>5s} {"u*":>6s} {"ratio":>6s} {"r(2R)":>6s} {"r_end":>6s} {"r_arm":>6s} {"u_half":>6s} {"u_bnd":>6s} {"r_bnd":>6s}  in2x')
  summ = {}
  for lab in LABELS:
    for seed in range(10):
      p = f'{RES}/{DIRS.get(lab, "rg")}/{lab}_{seed}.pkl'
      if not os.path.exists(p):
        continue
      first = first_exploration(pickle.load(open(p, 'rb')))
      if not first:
        continue
      rec = first[-1]; t = T.TASKS['AllegroBarLift'](seed)
      X = np.asarray(rec['X']); U = np.asarray(rec['W'])[:, :nu]
      off = U[:, [ia[a] for a in TH]] + np.asarray(t.u_offset)[[ia[a] for a in TH]] - np.asarray(t.x_0)[thq]
      amax = np.abs(off).max(0); jj = int(np.argmax(amax))
      kk = int(np.argmax(np.abs(off[:, jj]))); umax = off[kk, jj]; uend = off[-1, jj]
      dist, pts, nrm = gaps(m, d, X, gbar, gth)
      kmin = int(np.argmin(dist)); gmin, gend = dist[kmin], dist[-1]
      L, Le = lever(m, d, X, kmin, pts[kmin], nrm[kmin], thj[jj])
      rh = first[len(first) // 2]                                   # same joint, iterate halfway through the exploration
      uh = np.abs(np.asarray(rh['W'])[:, ia[TH[jj]]] + t.u_offset[ia[TH[jj]]] - t.x_0[thq[jj]]).max()
      ustar = MU * L / (Rth[jj] * max(gmin, 1e-4)); ustar_end = MU * L / (Rth[jj] * max(gend, 1e-4))
      ratio = abs(umax) / ustar
      ok = 0.5 <= ratio <= 2.0; ok2 = 0.5 <= 2 * ratio <= 2.0
      lb, ub = m.actuator_ctrlrange[ia[TH[jj]]] + t.u_offset[ia[TH[jj]]] - t.x_0[thq[jj]]
      ub_eq = bound_eq(Rth[jj], lb, ub)
      ratio_arm = abs(umax) / (MU * Le / (Rth[jj] * max(gmin, 1e-4)))
      summ.setdefault(lab, []).append((ok, ok2, gmin >= 0.005, 0.5 <= ratio_arm <= 2.0))
      print(f'{lab}_{seed:<4d} {int(rec["it"]):4d} {thj[jj]:>4s} {umax:+6.2f} {uend:+6.2f} {str(np.round(amax, 2).tolist()):>22s} '
            f'{1e3 * gmin:6.1f}m {1e3 * gend:6.1f}m {1e3 * L:5.1f}m {1e3 * Le:4.0f}m {ustar:6.3f} {ratio:6.2f} {2 * ratio:6.2f} '
            f'{abs(umax) / ustar_end:6.2f} {ratio_arm:6.2f} {uh:6.2f} {ub_eq:+6.2f} {umax / ub_eq:6.2f}  {"Y" if ok else "n"}')
  for lab, v in summ.items():
    v = np.array(v); far = v[:, 2]
    print(f'P-A1 {lab}: within factor 2 of u* (handoff R u = mu L / gap) on {v[:, 0].sum()}/{len(v)} seeds (pass needs >= 7/10); '
          f'with 2 R u: {v[:, 1].sum()}/{len(v)}; with effective arm: {v[:, 3].sum()}/{len(v)}; '
          f'excluding gap < 5 mm: {v[far, 0].sum()}/{far.sum()} (2Ru {v[far, 1].sum()}/{far.sum()})')

  print('\nacquisition ratio a = mu / (R range^2), range = ctrlrange width of the (offset-shifted) servo target')
  for name in ('AllegroBarLift', 'GripperCubeLift'):
    t = T.TASKS[name](0); mm = t.model; R = np.diag(np.asarray(t.R))
    rows = []
    for i in range(mm.nu):
      rg = float(np.diff(mm.actuator_ctrlrange[i])[0])
      rows.append(f'{mm.actuator(i).name}: R {R[i]:g} range {rg:.3f} a {MU / (R[i] * rg * rg):.3g}')
    print(f'{name} (nu {mm.nu}):')
    for i in range(0, len(rows), 3):
      print('  ' + ' | '.join(rows[i:i + 3]))


if __name__ == '__main__':
  main()
