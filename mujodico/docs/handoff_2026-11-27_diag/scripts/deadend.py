"""Dead-end test (2026-11-27 diag, proposal item 'dead-end test on the current plan').

Question: at the final state of a trajectory X, can the object's remaining goal error be reduced with the contacts the
trajectory USED, plus gravity and the environment?  If no candidate direction of object motion that decreases the goal
cost is feasible, the incumbent is a DEAD END: its contact mode cannot finish the task (e.g. a one-sided push when the
residual is +z; a flicked object in flight with no contact).  It prescribes nothing; it only reads the plan.

Generic for MuJoCo models:
  object DOFs  = DOFs of unactuated joints whose qpos is scored by the task (metric_Q or Q), outside the robot
  robot geoms  = geoms on bodies below an actuated joint;  env geoms = everything else (table, other objects, walls)
  used robot contacts = robot-object contacts within MARGIN_USED (6 mm) at ANY state of X, stored in the object frame and
                        re-expressed at the final pose (the contact modes the plan knows)
  env contacts = env-object contacts within MARGIN_ENV (3 mm) at the final state
Residual r in object-DOF velocity space (free joints: world translation + rotation vector to the goal, in qvel form;
slide / hinge: g - q), weighted by the task's pose weights -> descent direction d.  Candidate motion directions v with
v.d > 0: d itself, and its per-component pieces (free joints: translation, vertical, horizontal, rotation).
For each v (quasi-static acceleration test, LP):
    sum_c J_c^T f_c + tau_bias = alpha M v  (+ free angular slack when v has no rotation part),  alpha >= alpha_min
    robot contacts: f in the full (pyramidal) friction cone;
    env contacts: separating along v -> f = 0; penetrating along v -> v blocked;
                  sliding -> f = N (n - mu s_hat), N >= 0 (friction opposes the slip); rolling / sticking -> full cone.
Reachable if some v is feasible.  usage: see check_deadend.py."""
import numpy as np
import mujoco
from scipy.optimize import linprog

MARGIN_USED, MARGIN_ENV, NEDGE, TOL, ALPHA_MIN, FRAC_MIN = 0.006, 0.003, 8, 0.2, 1e-3, 0.5


def _robot_bodies(m):
  act = {int(m.actuator_trnid[a, 0]) for a in range(m.nu) if m.actuator_trntype[a] == mujoco.mjtTrn.mjTRN_JOINT}
  rob = np.zeros(m.nbody, bool)
  for b in range(1, m.nbody):
    p = int(m.body_parentid[b])
    own = any(int(m.body_jntadr[b]) + i in act for i in range(int(m.body_jntnum[b])))
    rob[b] = own or rob[p]
  return rob


def setup(task):
  """Object groups: unactuated, non-robot joints whose qpos is scored, grouped by their root body (child of the world)."""
  m = task.model
  rob = _robot_bodies(m)
  Q = np.diag(np.asarray(getattr(task, 'metric_Q', task.Q)))
  groups = {}
  for j in range(m.njnt):
    b = int(m.jnt_bodyid[j]); qa = int(m.jnt_qposadr[j])
    nq = {0: 7, 1: 4, 2: 1, 3: 1}[int(m.jnt_type[j])]
    if rob[b] or m.joint(j).name == 'clock' or not (Q[qa:qa + nq] > 0).any():
      continue
    root = b
    while int(m.body_parentid[root]) != 0:
      root = int(m.body_parentid[root])
    groups.setdefault(root, []).append(j)
  out = []
  for root, objj in groups.items():
    sub = [b for b in range(m.nbody) if _ancestor(m, b, root)]
    dofs = np.concatenate([np.arange(int(m.jnt_dofadr[j]), int(m.jnt_dofadr[j]) + {0: 6, 1: 3, 2: 1, 3: 1}[int(m.jnt_type[j])]) for j in objj])
    out.append(dict(m=m, rob=rob, objj=objj, objb=sub, dofs=dofs, Q=Q, name=m.body(root).name))
  return out


def _ancestor(m, b, root):
  while b != 0:
    if b == root:
      return True
    b = int(m.body_parentid[b])
  return False


def _contacts(S, x, margin):
  """MuJoCo contacts within margin at state x: list of (geom_obj, geom_other, other_is_robot, pos, normal_into_obj, mu, dist)."""
  m = S['m']
  gm0 = m.geom_margin.copy()
  m.geom_margin[:] = margin
  try:
    d = mujoco.MjData(m); d.qpos[:] = x[:m.nq]; d.qvel[:] = x[m.nq:m.nq + m.nv]
    mujoco.mj_forward(m, d)
    out = []
    for c in d.contact[:d.ncon]:
      g1, g2 = int(c.geom1), int(c.geom2); b1, b2 = int(m.geom_bodyid[g1]), int(m.geom_bodyid[g2])
      if c.dist > margin:
        continue
      n = np.array(c.frame[:3])            # normal from geom1 to geom2
      if b1 in S['objb'] and b2 not in S['objb']:
        go, gx, nin = g1, g2, -n            # force on the object (geom1) points against the normal
      elif b2 in S['objb'] and b1 not in S['objb']:
        go, gx, nin = g2, g1, n
      else:
        continue
      out.append((go, gx, bool(S['rob'][int(m.geom_bodyid[gx])]), np.array(c.pos), nin, float(c.friction[0]), float(c.dist)))
    return out, d
  finally:
    m.geom_margin[:] = gm0


def _residual(S, task, x):
  m = S['m']; g = np.asarray(task.x_goal); Q = S['Q']; r = []; w = []; parts = []
  for j in S['objj']:
    qa = int(m.jnt_qposadr[j]); t = int(m.jnt_type[j])
    if t == 0:
      p, q = x[qa:qa + 3], x[qa + 3:qa + 7]; pg, qg = g[qa:qa + 3], g[qa + 3:qa + 7]
      dq = np.zeros(4); mujoco.mju_mulQuat(dq, qg, np.array([q[0], -q[1], -q[2], -q[3]]))   # qg * q^-1 (world frame)
      if dq[0] < 0:
        dq = -dq
      rv = np.zeros(3); mujoco.mju_quat2Vel(rv, dq, 1.0)
      R = np.zeros(9); mujoco.mju_quat2Mat(R, q); R = R.reshape(3, 3)
      r += list(pg - p) + list(R.T @ rv)    # free joint qvel: world linear, LOCAL angular
      wr = np.mean(Q[qa + 3:qa + 7]) / 4   # w (1 - cos^2(th/2)) ~ w th^2 / 4
      w += list(Q[qa:qa + 3]) + [wr] * 3
      parts.append(('free', len(r) - 6))
    else:
      r.append(g[qa] - x[qa]); w.append(Q[qa]); parts.append(('1d', len(r) - 1))
  return np.array(r), np.array(w), parts


def _cone(n, mu, k=NEDGE):
  t1 = np.cross(n, [1.0, 0, 0] if abs(n[0]) < 0.9 else [0, 1.0, 0]); t1 /= np.linalg.norm(t1); t2 = np.cross(n, t1)
  return np.stack([n + mu * (np.cos(a) * t1 + np.sin(a) * t2) for a in np.linspace(0, 2 * np.pi, k, endpoint=False)], 1)


def robot_modes(S, X, every=1):
  """Contact MODES of the plan: for each state of X, the set of robot-object contacts within MARGIN_USED (simultaneous),
  in the object body frame; identical sets (3 mm / normal) are merged.  The empty mode (no robot contact) is always included."""
  m = S['m']; modes = [[]]
  def same(c1, c2):
    return c1[0] == c2[0] and np.linalg.norm(c1[1] - c2[1]) < 0.003 and c1[2] @ c2[2] > 0.9
  for k in range(0, X.shape[0], every):
    cs, d = _contacts(S, X[k], MARGIN_USED); cur = []
    for (go, gx, isr, pos, nin, mu, dist) in cs:
      if not isr:
        continue
      b = int(m.geom_bodyid[go]); R = d.xmat[b].reshape(3, 3); o = d.xpos[b]
      c = (b, R.T @ (pos - o), R.T @ nin, mu, m.geom(gx).name)
      if not any(same(c, c2) for c2 in cur):
        cur.append(c)
    if cur and not any(len(md) == len(cur) and all(any(same(c, c2) for c2 in md) for c in cur) for md in modes):
      modes.append(cur)
  return modes


def test(task, X, k=None, share=0.1, verbose=False):
  """Dead-end test at state X[k] (default: last), per object group whose weighted residual is >= share of the total.
  Reachable if some significant object has a feasible descent direction.  Returns dict(reachable, feasible, tried, ...)."""
  groups = setup(task)
  if not groups:
    return dict(reachable=True, why='no object DOFs')
  x = np.asarray(X[-1] if k is None else X[k])
  cost = []
  for S in groups:
    r, w, _ = _residual(S, task, x); cost.append(float(np.sum(w * r * r)))
  tot = sum(cost) or 1.0
  out = dict(reachable=False, frac=0.0, feasible=[], tried={}, n_used=0, n_env=0, groups={})
  for S, c in zip(groups, cost):
    if c < share * tot:
      continue
    r = _test_group(task, S, x, robot_modes(S, np.asarray(X)))   # contact modes of the whole plan
    out['groups'][S['name']] = dict(share=c / tot, **r)
    out['feasible'] += [f"{S['name']}:{f}" for f in r.get('feasible', [])]
    out['tried'].update({f"{S['name']}:{a}": b for a, b in r.get('tried', {}).items()})
    out['n_used'] += r.get('n_used', 0); out['n_env'] += r.get('n_env', 0)
    out['frac'] += (c / tot) * r['frac']
  for S, c in zip(groups, cost):
    if c < share * tot:
      out['frac'] += c / tot        # small residuals count as reducible (they do not decide the dead end)
  out['reachable'] = out['frac'] >= FRAC_MIN
  if verbose:
    print(out)
  return out


def _test_group(task, S, x, modes):
  m = S['m']
  env, d = _contacts(S, x, MARGIN_ENV)
  env = [c for c in env if not c[2]]
  dofs = S['dofs']; nd = len(dofs)
  M = np.zeros((m.nv, m.nv)); mujoco.mj_fullM(m, d, M); Moo = M[np.ix_(dofs, dofs)]
  tau = (-d.qfrc_bias + d.qfrc_passive)[dofs]
  r, w, parts = _residual(S, task, x)
  dvec = w * r
  if np.linalg.norm(dvec) < 1e-9:
    return dict(reachable=True, frac=1.0, why='at goal')
  # contact Jacobians (object DOFs) at the final pose
  def jac(b, p):
    jp_ = np.zeros((3, m.nv)); jr_ = np.zeros((3, m.nv)); mujoco.mj_jac(m, d, jp_, jr_, p, b)
    return jp_[:, dofs]
  def place(mode):
    out = []
    for (b, pl, nl, mu, nm) in mode:
      R = d.xmat[b].reshape(3, 3); p = d.xpos[b] + R @ pl; n = R @ nl
      out.append((jac(b, p), _cone(n, mu), nm))
    return out
  W = np.diag(w); cost0 = float(r @ W @ r)
  envc = [(jac(int(m.geom_bodyid[go]), pos), nin, mu, m.geom(gx).name) for (go, gx, isr, pos, nin, mu, dist) in env]
  # candidate directions
  cands = [('straight', r.copy()), ('full', dvec)]   # straight: v ∝ r removes the whole residual (frac 1)
  for kind, i in parts:
    if kind == 'free':
      lin = np.zeros(nd); lin[i:i + 3] = dvec[i:i + 3]
      vz = np.zeros(nd); vz[i + 2] = dvec[i + 2]
      vxy = np.zeros(nd); vxy[i:i + 2] = dvec[i:i + 2]
      rot = np.zeros(nd); rot[i + 3:i + 6] = dvec[i + 3:i + 6]
      cands += [('lin', lin), ('z', vz), ('xy', vxy), ('rot', rot)]
    elif nd > 1:
      e = np.zeros(nd); e[i] = dvec[i]; cands.append((f'dof{i}', e))
  rot_rows = np.zeros(nd, bool)   # rotational DOFs: incidental rotation is allowed when v has no rotation part
  for kind, i in parts:
    if kind == 'free':
      rot_rows[i + 3:i + 6] = True
  k_ = 0
  for j in S['objj']:   # planar objects (slide, slide, hinge): the hinge plays the free body's rotation
    t_ = int(m.jnt_type[j])
    if t_ == 3:
      rot_rows[k_] = True
    k_ += {0: 6, 1: 3, 2: 1, 3: 1}[t_]
  res = dict(reachable=False, frac=0.0, feasible=[], tried={}, n_used=len(modes) - 1, n_env=len(envc), resid=r.tolist())
  for name, v in cands:
    if np.linalg.norm(v) < 1e-9 * np.linalg.norm(dvec) or v @ dvec <= 0:
      continue
    v = v / np.linalg.norm(v)
    frac = float((v @ W @ r) ** 2 / (v @ W @ v) / cost0)   # share of the residual cost removable along v
    if frac <= res['frac']:
      res['tried'].setdefault(name, f'skip (frac {frac:.2f})'); continue
    ok_any = False; why_last = None
    for mi, mode in enumerate(modes):
      ok, why_last = _lp(mode, place, envc, v, Moo, tau, rot_rows, nd)
      if ok:
        ok_any = True; break
    res['tried'][name] = (f'feasible (mode {mi}, frac {frac:.2f})' if ok_any else (why_last or 'infeasible') + f' (frac {frac:.2f})')
    if ok_any:
      res['feasible'].append(name); res['frac'] = max(res['frac'], frac)
  res['reachable'] = res['frac'] >= FRAC_MIN
  return res


def _lp(mode, place, envc, v, Moo, tau, rot_rows, nd):
    cols = []; why = None
    for (J, C, nm) in place(mode):
      cols.append(J.T @ C)
    for (J, nin, mu, nm) in envc:
      u = J @ v; un = nin @ u; nu_ = np.linalg.norm(u)
      if nu_ < 1e-12 or un > TOL * nu_:
        continue                           # separating (or not moving): no force
      if un < -TOL * nu_:
        why = f'blocked by {nm}'; break
      s = u - un * nin; ns = np.linalg.norm(s)
      if ns > 1e-9:
        cols.append((J.T @ (nin - mu * s / ns))[:, None])
      else:
        cols.append(J.T @ _cone(nin, mu))
    if why:
      return False, why
    A = np.concatenate(cols, 1) if cols else np.zeros((nd, 0))
    nb = A.shape[1]
    free_rot = not np.any(v[rot_rows] != 0) and rot_rows.any()
    # unknowns: [beta (nb, >= 0), alpha (>= ALPHA_MIN), slack on rotation rows (free) if free_rot]
    Mv = Moo @ v
    Aeq = [A, -Mv[:, None]]
    bounds = [(0, None)] * nb + [(ALPHA_MIN, None)]
    if free_rot:
      Sl = np.zeros((nd, int(rot_rows.sum()))); Sl[np.where(rot_rows)[0], np.arange(int(rot_rows.sum()))] = 1.0
      Aeq.append(-Sl); bounds += [(None, None)] * Sl.shape[1]
    Aeq = np.concatenate(Aeq, 1)
    scale = max(1.0, np.abs(tau).max())
    lp = linprog(np.zeros(Aeq.shape[1]), A_eq=Aeq / scale, b_eq=-tau / scale, bounds=bounds, method='highs')
    return lp.status == 0, None


def residual_goal(task, X, res=None):
  """Goal for a residual exploration from a dead-end incumbent: every scored pose component frozen at the incumbent's final
  value, except the dominant UNREACHABLE component of the dominant object (free joint: 'xy', 'z' or 'rot'; 1-D: one DOF),
  which keeps the true goal.  Velocities keep the goal (at rest).  Returns (goal vector, component name) or None."""
  if res is None:
    res = test(task, X)
  if res.get('reachable', True) or not res.get('groups'):
    return None
  x = np.asarray(X[-1]); g = np.array(task.x_goal, float); gr = g.copy()
  groups = {S['name']: S for S in setup(task)}
  best = None
  for name, info in res['groups'].items():
    S = groups[name]; m = S['m']; r, w, parts = _residual(S, task, x)
    tried = info.get('tried', {})
    comps = []
    for kind, i in parts:
      if kind == 'free':
        comps += [('xy', w[i] * r[i] ** 2 + w[i + 1] * r[i + 1] ** 2), ('z', w[i + 2] * r[i + 2] ** 2),
                  ('rot', float(np.sum(w[i + 3:i + 6] * r[i + 3:i + 6] ** 2)))]
      else:
        comps.append((f'dof{i}', w[i] * r[i] ** 2))
    for cname, c in comps:
      st = tried.get(cname, 'infeasible')
      if st.startswith(('infeasible', 'blocked')) and (best is None or info['share'] * c > best[0]):
        best = (info['share'] * c, name, cname)
  if best is None:
    return None
  # freeze every object's scored pose at the incumbent's final state ...
  for S in groups.values():
    m = S['m']
    for j in S['objj']:
      qa = int(m.jnt_qposadr[j]); nq = {0: 7, 1: 4, 2: 1, 3: 1}[int(m.jnt_type[j])]
      gr[qa:qa + nq] = x[qa:qa + nq]
  # ... except the chosen component, which keeps the true goal
  S = groups[best[1]]; m = S['m']; _, _, parts = _residual(S, task, x)
  k = 0
  for j in S['objj']:
    qa = int(m.jnt_qposadr[j]); t = int(m.jnt_type[j])
    if t == 0:
      sel = {'xy': [qa, qa + 1], 'z': [qa + 2], 'rot': list(range(qa + 3, qa + 7))}.get(best[2], [])
      gr[sel] = g[sel]
    elif best[2] == f'dof{k}':
      gr[qa] = g[qa]
    k += 6 if t == 0 else 1
  return gr, f'{best[1]}:{best[2]}'
