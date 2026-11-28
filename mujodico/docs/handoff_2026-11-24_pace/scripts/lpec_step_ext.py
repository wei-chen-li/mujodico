"""EXTENDED LPEC step (2026-11-24, copy of handoff_2026-11-22/scripts/lpec_step.py; selected by LPEC_EXT=1 in
lfddp_v_bench.py; use with --lpec-solver grb).  Additions, for ROBOT-OBJECT contact pairs only (contact list):
  candidate press: the biactive press/separate branch is also offered to open contacts with gap < LPEC_DCAND (2 cm);
  release: every active (pressing) contact-stage gets a binary zr: keep (zr = 1, linearized law as before) or release
           (zr = 0: force -> 0 on its edges, gap may open: gap + gx dx >= 0).
Original docstring follows.
LPEC branch step at a plan, as a function (the in-process version of lpec.py --quad 1, gurobipy).

make_lpec(task, S, truem, lms) -> step(us, D, log=None) -> dict(nbi, U1, goal_true, pressed, pred, time, msg) or
  dict(nbi=0) when the plan has no biactive contact (B-stationary: no branch to take).

Linearization about the plan's TRUE-law trajectory (X*, U*, CF* = true-law contact forces); per stage k, contact j:
  non-biactive: dcf = Phi_x dx + Phi_u du (contact law linearized at smoothing 1e-3 of the base)
  biactive (gap < GAP_TOL, normal force < F_TOL), binary z: press (gap stays closed, extra lifted force s >= 0 on its
  edges) or separate (s = 0, gap stays >= 0).
Objective: second-order model of the task cost (PSD-projected stage/terminal blocks); trust region |du|_inf <= D within
the control bounds.  Branch set from the MILP (linear objective), then the convex QP with those binaries fixed.
The step's controls U* + du are returned with their true-law goal; the caller re-solves from them."""
import os, time
import numpy as np
import scipy.sparse as sp
import jax, jax.numpy as jp
from mujodico.examples.methods import util
from mujodico.trajopt._src import transcriptions as trx

GAP_TOL, F_TOL, M_F, M_G = 1e-3, 1e-6, 5.0, 0.05


def _grb(c, A, lo, hi, lb, ub, integ, Qobj=None, time_limit=None, extra=None, start=None):
  import gurobipy as gp
  from gurobipy import GRB
  m = gp.Model(env=_env()); m.setParam('TimeLimit', time_limit or int(os.environ.get('GRB_TL', 300)))
  m.setParam('MIPGap', 1e-4); m.setParam('DualReductions', 0)
  # GRB_THREADS caps Gurobi's threads (0 = Gurobi default: all cores). 2026-11-24 PACE: uncapped MILPs from several solver
  # processes per node oversubscribed the cores (MILPs 100-440 s, hitting the 300 s TimeLimit); pace_env.sh sets 2 / 60 s.
  m.setParam('Threads', int(os.environ.get('GRB_THREADS', 0)))
  vt = np.where(integ > 0, GRB.BINARY, GRB.CONTINUOUS)
  x = m.addMVar(len(c), lb=np.where(np.isinf(lb), -GRB.INFINITY, lb), ub=np.where(np.isinf(ub), GRB.INFINITY, ub), vtype=vt)
  A = sp.csr_matrix(A, copy=True); A.data[np.abs(A.data) < 1e-9] = 0.0; A.eliminate_zeros()
  eq = np.flatnonzero(lo == hi); le = np.flatnonzero(np.isinf(lo) & ~np.isinf(hi)); ge = np.flatnonzero(~np.isinf(lo) & (lo != hi))
  rng = np.flatnonzero(~np.isinf(lo) & ~np.isinf(hi) & (lo != hi))
  if eq.size: m.addConstr(A[eq] @ x == lo[eq])
  if le.size: m.addConstr(A[le] @ x <= hi[le])
  if ge.size: m.addConstr(A[ge] @ x >= lo[ge])
  if rng.size: m.addConstr(A[rng] @ x <= hi[rng])
  obj = c @ x
  if Qobj is not None:
    Qc = sp.csr_matrix(Qobj, copy=True); Qc.data[np.abs(Qc.data) < 1e-8] = 0.0; Qc.eliminate_zeros()
    obj = obj + 0.5 * (x @ Qc @ x)
    m.setParam('Method', 2); m.setParam('NumericFocus', 1)
  m.setObjective(obj, GRB.MINIMIZE)
  for k_, v_ in (extra or {}).items():
    m.setParam(k_, v_)
  if start is not None:   # MIP start (extended LPEC: the zero step, all contacts kept, is feasible by construction)
    x.Start = start
  m.optimize()
  ok = m.SolCount > 0
  return (np.asarray(x.X) if ok else None), f'status {m.Status} obj {m.ObjVal if ok else float("nan"):.4g}'


_ENV = None
def _env():
  global _ENV
  if _ENV is None:
    import gurobipy as gp
    _ENV = gp.Env(empty=True); _ENV.setParam('OutputFlag', 0); _ENV.start()
  return _ENV


def make_lpec(task, S, truem, lms):
  trans = lms.transcription
  nu, ncf, N, nx, nq = S.nu, S.ncf, S.N, task.nx, task.model.nq
  mm = trx.mjx.put_model(task.model, impl='jax', contact_approximation=task.contact_approx, contact_smoothing=task.contact_smoothing)
  cf_addr, contacts = trx._extract_contact_indices(mm)
  d0 = trx.mjx.make_data(mm, impl=mm.impl)
  first = np.array([c.cf_index for c in contacts])
  edges = [list(range(c.cf_index, c.cf_index + (2 * (c.dim - 1) if c.type == trx._Contact.Type.PYRAMIDAL else 1))) for c in contacts]
  gapf = lambda x: trx.mjx.fwd_position(mm, d0.replace(qpos=x[:nq]))._impl.efc_pos[cf_addr][first]
  ts = truem.transcription.true_step
  # robot-object contact rows (contact-list indices), as the closure term
  import sys as _sys
  _sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
  import closure as _CL
  try:
    _, _O, _ = _CL.spec(task)
    RO = np.array(sorted({k for o in _O for pidx in o['pair_idx'] for k in pidx}), int)
  except ValueError:
    RO = np.zeros(0, int)
  D_CAND = float(os.environ.get('LPEC_DCAND', '0.02'))
  print('lpec_ext: robot-object contacts', RO.tolist(), 'candidate gap', D_CAND, flush=True)
  eps = jp.asarray(S.base * 1e-3)
  CPU = jax.devices('cpu')[0]

  @jax.jit
  def linearize(X, U, CF, P):
    def st(x, u, c, xn):
      w = jp.concatenate([u, c])
      fv = trans.dynamics(x, w)
      fx, fw = jax.jacfwd(trans.dynamics, argnums=(0, 1))(x, w)
      Lx, Lu = jax.jacfwd(S.law, argnums=(0, 1))(x, u, eps)
      g, gx = gapf(x), jax.jacfwd(gapf)(x)
      lx, lu = jax.grad(S.lst, (0, 1))(x, u, P)
      (hxx, _), (_, huu) = jax.hessian(S.lst, (0, 1))(x, u, P)
      return fv - xn, fx, fw[:, :nu], fw[:, nu:], Lx, Lu, g, gx, lx, lu, hxx, huu
    out = jax.vmap(st)(X[:-1], U, CF, X[1:])
    return out + (jax.grad(S.lterm)(X[-1], P), jax.hessian(S.lterm)(X[-1], P))
  true_cf = jax.jit(jax.vmap(lambda x, u: ts(x, u, jp.asarray(0.0))[1]))
  # the linearization runs on the GPU, served from an on-disk export (tracing/compiling once across processes)
  DEV = jax.devices()[0]
  lin_fn = linearize
  if os.environ.get('PLF_FN_EXPORT', '1') != '0' and getattr(lms.solver, 'export_key', None) and lms.solver.export_dir:
    import hashlib
    from hs_export import ExportedJit
    _k = hashlib.sha256('|'.join((lms.solver.export_key, getattr(truem.solver, 'export_key', '') or '',
                                  hashlib.sha256(open(os.path.abspath(__file__), 'rb').read()).hexdigest())).encode()).hexdigest()
    lin_fn = ExportedJit(linearize, 'lpec_lin', _k, lms.solver.export_dir)
  Qm = np.asarray(getattr(task, 'metric_Q', task.Q))
  goal = lambda Xe: float(util.state_cost(Qm, task.x_goal, np.asarray(Xe[-1]), task.quaternion_w_idxs))
  ulb, uub = (np.asarray(b_, float) for b_ in task.u_bounds)
  cache = {}

  def build(us):
    """linearization + constraint matrix at the plan us (cached: shrinking the radius reuses it)."""
    key = np.asarray(us).tobytes()
    if key in cache:
      return cache[key]
    cache.clear()
    tb = time.perf_counter()
    us = jax.device_put(jp.asarray(np.asarray(us)), CPU)
    X, _ = truem._rollout(jax.device_put(jp.asarray(task.x_0), CPU), us, jp.asarray(0.0))
    CF = true_cf(X[:-1], us)
    P = trans.params
    dfc, fx, fu, fc, Lx, Lu, gap, gx, lx, lu, hxx, huu, lN, hNN = [np.asarray(a) for a in lin_fn(*jax.device_put((X, us, CF, P), DEV))]
    t_lin = time.perf_counter() - tb; tb = time.perf_counter()
    nrm = np.asarray(CF) @ np.asarray(S.G).T
    bmask = (gap < GAP_TOL) & (nrm < F_TOL)
    rmask = np.zeros_like(bmask)
    if RO.size:
      bmask[:, RO] |= (gap[:, RO] < D_CAND) & (nrm[:, RO] < F_TOL)          # candidate press (open, near)
      rmask[:, RO] = (gap[:, RO] < GAP_TOL) & (nrm[:, RO] >= F_TOL)          # release candidates (active)
    bi = list(zip(*np.nonzero(bmask)))
    rel = list(zip(*np.nonzero(rmask)))
    CFn = np.asarray(CF)
    MF2 = max(M_F, 2.0 * float(np.abs(CFn).max()) if CFn.size else M_F)
    ix = lambda k: k * nx
    iu0 = (N + 1) * nx; iu = lambda k: iu0 + k * nu
    ic0 = iu0 + N * nu; ic = lambda k: ic0 + k * ncf
    is0 = ic0 + N * ncf
    bedges = [(b, e) for b, (k, j) in enumerate(bi) for e in edges[j]]
    iz0 = is0 + len(bedges)
    redges = [(b, e) for b, (k, j) in enumerate(rel) for e in edges[j]]
    it0 = iz0 + len(bi); izr0 = it0 + len(redges); nvar = izr0 + len(rel)
    rslack = {(rel[b][0], e): it0 + n_ for n_, (b, e) in enumerate(redges)}
    rows, cols, vals, lo, hi = [], [], [], [], []
    r = [0]
    def add(entries, l, h):
      for c_, v_ in entries:
        rows.append(r[0]); cols.append(c_); vals.append(v_)
      lo.append(l); hi.append(h); r[0] += 1
    for k in range(N):                                   # dynamics
      for i in range(nx):
        ent = [(ix(k + 1) + i, -1.0)]
        ent += [(ix(k) + a, fx[k, i, a]) for a in np.nonzero(fx[k, i])[0]]
        ent += [(iu(k) + a, fu[k, i, a]) for a in np.nonzero(fu[k, i])[0]]
        ent += [(ic(k) + a, fc[k, i, a]) for a in np.nonzero(fc[k, i])[0]]
        add(ent, -dfc[k, i], -dfc[k, i])
    bslack = {(bi[b][0], e): is0 + n_ for n_, (b, e) in enumerate(bedges)}
    for k in range(N):                                   # contact law (slack s on biactive edges)
      for e in range(ncf):
        ent = [(ic(k) + e, 1.0)]
        ent += [(ix(k) + a, -Lx[k, e, a]) for a in np.nonzero(Lx[k, e])[0]]
        ent += [(iu(k) + a, -Lu[k, e, a]) for a in np.nonzero(Lu[k, e])[0]]
        if (k, e) in bslack:
          ent.append((bslack[(k, e)], -1.0))
        if (k, e) in rslack:
          ent.append((rslack[(k, e)], -1.0))
        add(ent, 0.0, 0.0)
    for b, (k, j) in enumerate(bi):                      # biactive branches
      z = iz0 + b
      for e in edges[j]:
        add([(bslack[(k, e)], 1.0), (z, -M_F)], -np.inf, 0.0)
      gent = [(ix(k) + a, gx[k, j, a]) for a in np.nonzero(gx[k, j])[0]]
      add(gent, -max(gap[k, j], 0.0), np.inf)
      add(gent + [(z, M_G)], -np.inf, M_G - gap[k, j])
    for b, (k, j) in enumerate(rel):                     # release branches (zr = 1 keep, zr = 0 release)
      zr = izr0 + b
      for e in edges[j]:
        t_ = rslack[(k, e)]
        add([(t_, 1.0), (zr, MF2)], -np.inf, MF2)        #  t <= MF2 (1 - zr)
        add([(t_, -1.0), (zr, MF2)], -np.inf, MF2)       # -t <= MF2 (1 - zr)
        add([(ic(k) + e, 1.0), (zr, -MF2)], -np.inf, -CFn[k, e])   # cf + dcf <= MF2 zr
        add([(ic(k) + e, 1.0), (zr, MF2)], -CFn[k, e], np.inf)     # cf + dcf >= -MF2 zr
      gent = [(ix(k) + a, gx[k, j, a]) for a in np.nonzero(gx[k, j])[0]]
      add(gent + [(zr, M_G)], -gap[k, j], np.inf)        # released: gap + gx dx >= 0
    A = sp.csr_matrix((vals, (rows, cols)), shape=(r[0], nvar))
    c = np.zeros(nvar)
    for k in range(N):
      c[ix(k):ix(k) + nx] += lx[k]; c[iu(k):iu(k) + nu] += lu[k]
    c[ix(N):ix(N) + nx] += lN
    qr, qc, qv = [], [], []
    def addblk(H_, off):
      w_, V_ = np.linalg.eigh(0.5 * (H_ + H_.T))
      H_ = (V_ * np.maximum(w_, 0.0)) @ V_.T
      H_[np.abs(H_) < 1e-12] = 0.0
      ii, jj = np.nonzero(H_)
      qr.extend(off + ii); qc.extend(off + jj); qv.extend(H_[ii, jj])
    for k in range(N):
      addblk(hxx[k] + 1e-8 * np.eye(nx), ix(k)); addblk(huu[k] + 1e-8 * np.eye(nu), iu(k))
    addblk(hNN + 1e-8 * np.eye(nx), ix(N))
    Qobj = sp.coo_matrix((qv, (qr, qc)), shape=(nvar, nvar))
    out = dict(rel=rel, it0=it0, izr0=izr0, MF2=MF2, t_lin=t_lin, t_build=time.perf_counter() - tb, bi=bi, A=A, lo=np.array(lo), hi=np.array(hi), c=c, Q=Qobj, nvar=nvar, iu0=iu0, ic0=ic0, iz0=iz0,
               U0=np.asarray(us), iu=iu)
    cache[key] = out
    return out

  def step(us, D, branch_only=False):
    t0 = time.perf_counter()
    m = build(us)
    bi = m['bi']; rel = m['rel']; it0, izr0 = m['it0'], m['izr0']
    if not bi and not rel:
      return dict(nbi=0, time=time.perf_counter() - t0)
    nvar, iu0, ic0, iz0, iu, U0 = m['nvar'], m['iu0'], m['ic0'], m['iz0'], m['iu'], m['U0']
    lb = np.full(nvar, -np.inf); ub = np.full(nvar, np.inf)
    lb[:iu0] = -0.5; ub[:iu0] = 0.5
    lb[0:nx] = 0.0; ub[0:nx] = 0.0
    for k in range(N):
      lb[iu(k):iu(k) + nu] = np.maximum(-D, ulb - U0[k]); ub[iu(k):iu(k) + nu] = np.minimum(D, uub - U0[k])
    is0 = ic0 + N * ncf
    lb[ic0:is0] = -10 * M_F; ub[ic0:is0] = 10 * M_F
    lb[is0:iz0] = 0.0; ub[is0:iz0] = M_F
    lb[iz0:it0] = 0.0; ub[iz0:it0] = 1.0
    lb[it0:izr0] = -m['MF2']; ub[it0:izr0] = m['MF2']
    lb[izr0:] = 0.0; ub[izr0:] = 1.0
    integ = np.zeros(nvar); integ[iz0:it0] = 1; integ[izr0:] = 1
    tb = time.perf_counter()
    st0 = np.zeros(nvar); st0[izr0:] = 1.0   # zero step: keep every active contact, press nothing
    x0, msg0 = _grb(m['c'], m['A'], m['lo'], m['hi'], lb, ub, integ, start=st0)
    t_milp = time.perf_counter() - tb; tb = time.perf_counter()
    if x0 is None:
      return dict(nbi=len(bi) + len(rel), U1=None, msg='MILP: ' + msg0, time=time.perf_counter() - t0)
    if branch_only:   # the MILP's branch choice only (the step itself is computed elsewhere)
      return dict(nbi=len(bi), bi=bi, zs=np.round(x0[iz0:]).astype(int), t_milp=t_milp, t_lin=m.get('t_lin'),
                  time=time.perf_counter() - t0, msg=msg0)
    lbq, ubq = lb.copy(), ub.copy()
    zf = np.round(x0[iz0:it0]); lbq[iz0:it0] = zf; ubq[iz0:it0] = zf
    zrf = np.round(x0[izr0:]); lbq[izr0:] = zrf; ubq[izr0:] = zrf
    v, msg = _grb(m['c'], m['A'], m['lo'], m['hi'], lbq, ubq, np.zeros(nvar), m['Q'])
    if v is None:
      v, msg = _grb(m['c'], m['A'], m['lo'], m['hi'], lbq, ubq, np.zeros(nvar), m['Q'], extra=dict(NumericFocus=3, BarHomogeneous=1))
      if v is None:
        v, msg = x0, 'QP failed; MILP step'
    t_qp = time.perf_counter() - tb
    du = v[iu0:ic0].reshape(N, nu)
    U1 = np.clip(U0 + du, ulb, uub)
    X1, _ = truem._rollout(jax.device_put(jp.asarray(task.x_0), CPU), jax.device_put(jp.asarray(U1), CPU), jp.asarray(0.0))
    zs = np.round(v[iz0:it0]).astype(int); zrs = np.round(v[izr0:]).astype(int)
    return dict(nbi=len(bi) + len(rel), nrel=len(rel), released=int((zrs == 0).sum()), U1=U1, goal_true=goal(np.asarray(X1)),
                pressed=int(zs.sum()), msg=msg,
                time=time.perf_counter() - t0, t_lin=m.get('t_lin'), t_build=m.get('t_build'), t_milp=t_milp, t_qp=t_qp,
                nvar=nvar, ncons=m['A'].shape[0], nnz=m['A'].nnz, bi=bi, zs=zs, pred=float(m['c'] @ v + 0.5 * v @ (m['Q'] @ v)))
  return step
