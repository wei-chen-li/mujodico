"""LPEC (linear program with equilibrium constraints) branch step at a returned plan.

Linearize the lifted problem about the plan's TRUE-law trajectory (X*, U*, CF* = true-law contact forces):
  dynamics  dx_{k+1} = f_x dx_k + f_u du_k + f_cf dcf_k + d_k          (d_k: defect of the lifted dynamics, e.g.
                                                                         joint-limit forces the planning law omits)
  per stage k and contact j (gap phi_kj, true normal force n_kj):
    non-biactive: dcf_kj = Phi_x dx_k + Phi_u du_k                      (contact law, linearized; smoothing 1e-3)
    biactive (phi < GAP_TOL, n < F_TOL), binary z:
       z = 1 "press":    gap stays closed (phi + grad_phi dx = 0), extra lifted force s >= 0 on its edges
       z = 0 "separate": force follows the law (s = 0), gap stays >= 0
       encoded: dcf = Phi_x dx + Phi_u du + s,  0 <= s <= M_F z,  0 <= phi + grad_phi dx <= M_G (1 - z)
  objective: first-order change of the task cost (stage + terminal), trust region |du|_inf <= Delta,
             controls kept within their bounds.
Solved exactly as a MILP (HiGHS via scipy.optimize.milp).  For each Delta: predicted decrease, branches
pressed, true-law goal of U* + du; the lifted LPEC plan (X*+dx, U*+du, CF*+dcf) is saved for a re-solve.
usage: lpec.py <Task> <plan.npz> <out_prefix> [--deltas 0.02,0.05,0.1,0.2] [--mf 5] [--mg 0.05]"""
import sys, os, time, json, numpy as np
import scipy.sparse as sp
from scipy.optimize import milp, LinearConstraint, Bounds
H_ = '/storage/ice1/5/3/gchou3/mujodico-dev/mujodico_transfer_2026-11-24/mujodico-main-dev/mujodico/docs'
sys.path.insert(0, H_ + '/handoff_2026-11-22/scripts'); sys.path.insert(0, H_ + '/handoff_2026-11-14/followup/scripts')
import jax, jax.numpy as jp
jax.config.update('jax_enable_x64', True)
from mujodico.examples.benchmark_ippas import make_task
from mujodico.examples.methods import IppasLiftedMultipleShooting, util
from mujodico.trajopt._src import transcriptions as trx
import hard_tasks, extra_tasks  # noqa
from reloc_lms import LMS_KW
from lfddp import LFDDP

name, plan_f, outp = sys.argv[1:4]
args = sys.argv[4:]
opt = lambda k, d, f=float: f(args[args.index(k) + 1]) if k in args else d
deltas = [float(v) for v in opt('--deltas', '0.02,0.05,0.1,0.2', str).split(',')]
M_F, M_G = opt('--mf', 5.0), opt('--mg', 0.05)
solver = opt('--solver', 'gurobipy', str)
nobranch = opt('--nobranch', 0, int)   # ablation: QP step with every branch binary fixed to 0 (no pressing at grazes)
quad = opt('--quad', 1, int)   # 1: second-order cost model (MIQP); 0: linear (classical LPEC, MILP)   # gurobi (gurobi_cl on an MPS file) | highs (scipy.optimize.milp)


def write_mps(path, c, A, lo, hi, lb, ub, integ, Qobj=None):
  """Free-format MPS of  min c'x  s.t.  lo <= A x <= hi,  lb <= x <= ub,  x_i integer where integ_i."""
  A = sp.csc_matrix(A)
  m, n = A.shape
  kind, rhs, rng = [], np.zeros(m), {}
  for i in range(m):
    if lo[i] == hi[i]: kind.append('E'); rhs[i] = lo[i]
    elif np.isinf(lo[i]): kind.append('L'); rhs[i] = hi[i]
    elif np.isinf(hi[i]): kind.append('G'); rhs[i] = lo[i]
    else: kind.append('G'); rhs[i] = lo[i]; rng[i] = hi[i] - lo[i]
  with open(path, 'w') as f:
    f.write('NAME LPEC\nROWS\n N obj\n')
    f.writelines(f' {kind[i]} r{i}\n' for i in range(m))
    f.write('COLUMNS\n')
    inint = False
    for j in range(n):
      if integ[j] and not inint:
        f.write(" M1 'MARKER' 'INTORG'\n"); inint = True
      if not integ[j] and inint:
        f.write(" M2 'MARKER' 'INTEND'\n"); inint = False
      if c[j] != 0.0:
        f.write(f' x{j} obj {c[j]:.17g}\n')
      col = A.getcol(j) if False else None
      st, en = A.indptr[j], A.indptr[j + 1]
      for ii, vv in zip(A.indices[st:en], A.data[st:en]):
        f.write(f' x{j} r{ii} {vv:.17g}\n')
      if c[j] == 0.0 and st == en:
        f.write(f' x{j} obj 0\n')
    if inint:
      f.write(" M2 'MARKER' 'INTEND'\n")
    f.write('RHS\n')
    f.writelines(f' rhs r{i} {rhs[i]:.17g}\n' for i in range(m) if rhs[i] != 0.0)
    if rng:
      f.write('RANGES\n')
      f.writelines(f' rng r{i} {v:.17g}\n' for i, v in rng.items())
    f.write('BOUNDS\n')
    for j in range(n):
      l, u = lb[j], ub[j]
      if l == u: f.write(f' FX bnd x{j} {l:.17g}\n'); continue
      if np.isinf(l) and np.isinf(u): f.write(f' FR bnd x{j}\n'); continue
      if np.isinf(l): f.write(f' MI bnd x{j}\n')
      else: f.write(f' LO bnd x{j} {l:.17g}\n')
      if not np.isinf(u): f.write(f' UP bnd x{j} {u:.17g}\n')
    if Qobj is not None:   # objective 1/2 x'Qx: QUADOBJ (after BOUNDS) lists the lower triangle
      Ql = sp.tril(sp.coo_matrix(Qobj)).tocoo()
      f.write('QUADOBJ\n')
      f.writelines(f' x{i} x{j} {v:.17g}\n' for i, j, v in zip(Ql.row, Ql.col, Ql.data) if v != 0.0)
    f.write('ENDATA\n')


def solve_gurobipy(c, A, lo, hi, lb, ub, integ, Qobj=None, time_limit=int(os.environ.get('GRB_TL', 300)), start=None, log=None, extra=None):
  import gurobipy as gp, types
  from gurobipy import GRB
  m = gp.Model(); m.setParam('OutputFlag', 0); m.setParam('TimeLimit', time_limit); m.setParam('MIPGap', 1e-4)
  m.setParam('DualReductions', 0)
  if log: m.setParam('OutputFlag', 1); m.setParam('LogToConsole', 0); m.setParam('LogFile', log)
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
  m.setObjective(obj, GRB.MINIMIZE)
  if Qobj is not None:
    m.setParam('Method', 2); m.setParam('NumericFocus', 1)
  if start is not None:
    x.Start = start; m.setParam('MIPFocus', 1)
  for k_, v_ in (extra or {}).items():
    m.setParam(k_, v_)
  m.optimize()
  names = {GRB.OPTIMAL: 'optimal', GRB.INFEASIBLE: 'infeasible', GRB.UNBOUNDED: 'unbounded', GRB.TIME_LIMIT: 'time_limit',
           GRB.INF_OR_UNBD: 'inf_or_unbd', GRB.NUMERIC: 'numeric', GRB.SUBOPTIMAL: 'suboptimal'}
  ok = m.SolCount > 0
  return types.SimpleNamespace(x=np.asarray(x.X) if ok else None, status=0 if ok else 1,
                               message=f"{names.get(m.Status, m.Status)} obj {m.ObjVal if ok else float('nan'):.4g} gap {m.MIPGap if ok and m.IsMIP else 0:.1e}")


def solve_gurobi(c, A, lo, hi, lb, ub, integ, stem, Qobj=None):
  import subprocess, types
  write_mps(stem + '.mps', c, A, lo, hi, lb, ub, integ, Qobj)
  cmd = ['/opt/gurobi1303/linux64/bin/gurobi_cl', f'ResultFile={stem}.sol', 'TimeLimit=300', 'MIPGap=1e-4',
         f'LogFile={stem}.grblog', stem + '.mps']
  p = subprocess.run(cmd, capture_output=True, text=True)
  x = np.zeros(len(c)); got = False
  try:
    for line in open(stem + '.sol'):
      if line.startswith('#') or not line.strip():
        continue
      nm, val = line.split()
      x[int(nm[1:])] = float(val); got = True
  except FileNotFoundError:
    pass
  status = 0 if got else 1
  msg = [l for l in p.stdout.splitlines() if 'optimal' in l.lower() or 'infeasible' in l.lower() or 'Explored' in l][-2:]
  return types.SimpleNamespace(x=x if got else None, status=status, message=' | '.join(msg))
GAP_TOL, F_TOL = 1e-3, 1e-6
seed = int(plan_f.split('_')[-1].split('.')[0])
task = make_task(name, seed)
lms = IppasLiftedMultipleShooting(task, smoothing_schedule=[dict(smoothing=1.0, iters=10, hess=[1, 0, 0])], max_iter=10, **LMS_KW)
truem = IppasLiftedMultipleShooting(task)
S = LFDDP(task, lms)
trans = lms.transcription; P = trans.params
nu, ncf, N, nx, nq = S.nu, S.ncf, S.N, task.nx, task.model.nq
mm = trx.mjx.put_model(task.model, impl='jax', contact_approximation=task.contact_approx, contact_smoothing=task.contact_smoothing)
cf_addr, contacts = trx._extract_contact_indices(mm)
d0 = trx.mjx.make_data(mm, impl=mm.impl)
first = np.array([c.cf_index for c in contacts]); ncon = len(contacts)
edges = [list(range(c.cf_index, c.cf_index + (2 * (c.dim - 1) if c.type == trx._Contact.Type.PYRAMIDAL else 1))) for c in contacts]
gapf = lambda x: trx.mjx.fwd_position(mm, d0.replace(qpos=x[:nq]))._impl.efc_pos[cf_addr][first]
_ts = truem.transcription.true_step
eps = jp.asarray(S.base * 1e-3)

@jax.jit
def linearize(X, U, CF):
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

us = jp.asarray(np.load(plan_f)['us'])
X, _ = truem.rollout(task.x_0, np.asarray(us), 0.0); X = jp.asarray(X)
CF = jax.jit(jax.vmap(lambda x, u: _ts(x, u, jp.asarray(0.0))[1]))(X[:-1], us)
Qm = getattr(task, 'metric_Q', task.Q)
goal = lambda Xe: float(util.state_cost(Qm, task.x_goal, np.asarray(Xe[-1]), task.quaternion_w_idxs))
t0 = time.perf_counter()
dfc, fx, fu, fc, Lx, Lu, gap, gx, lx, lu, hxx, huu, lN, hNN = [np.asarray(a) for a in linearize(X, us, CF)]
nrm = np.asarray(CF) @ np.asarray(S.G).T
bi = list(zip(*np.nonzero((gap < GAP_TOL) & (nrm < F_TOL))))
print(f'plan goal {goal(X):.4f}; biactive (stage, contact): {len(bi)} {bi}; linearization {time.perf_counter() - t0:.1f} s', flush=True)

# variable layout: dx (N+1)*nx | du N*nu | dcf N*ncf | s (per biactive edge) | z (per biactive index)
ix = lambda k: k * nx
iu0 = (N + 1) * nx; iu = lambda k: iu0 + k * nu
ic0 = iu0 + N * nu; ic = lambda k: ic0 + k * ncf
is0 = ic0 + N * ncf
bedges = [(b, e) for b, (k, j) in enumerate(bi) for e in edges[j]]
iz0 = is0 + len(bedges); nvar = iz0 + len(bi)
rows, cols, vals, lo, hi = [], [], [], [], []
r = 0
def add(entries, l, h):
  global r
  for c_, v_ in entries:
    rows.append(r); cols.append(c_); vals.append(v_)
  lo.append(l); hi.append(h); r += 1
# dynamics
for k in range(N):
  for i in range(nx):
    ent = [(ix(k + 1) + i, -1.0)]
    ent += [(ix(k) + a, fx[k, i, a]) for a in np.nonzero(fx[k, i])[0]]
    ent += [(iu(k) + a, fu[k, i, a]) for a in np.nonzero(fu[k, i])[0]]
    ent += [(ic(k) + a, fc[k, i, a]) for a in np.nonzero(fc[k, i])[0]]
    add(ent, -dfc[k, i], -dfc[k, i])
# contact law (with slack s on biactive edges)
bslack = {}
for n_, (b, e) in enumerate(bedges):
  bslack[(bi[b][0], e)] = is0 + n_
for k in range(N):
  for e in range(ncf):
    ent = [(ic(k) + e, 1.0)]
    ent += [(ix(k) + a, -Lx[k, e, a]) for a in np.nonzero(Lx[k, e])[0]]
    ent += [(iu(k) + a, -Lu[k, e, a]) for a in np.nonzero(Lu[k, e])[0]]
    if (k, e) in bslack:
      ent.append((bslack[(k, e)], -1.0))
    add(ent, 0.0, 0.0)
# biactive branches
for b, (k, j) in enumerate(bi):
  z = iz0 + b
  for e in edges[j]:
    add([(bslack[(k, e)], 1.0), (z, -M_F)], -np.inf, 0.0)               # s <= M_F z
  gent = [(ix(k) + a, gx[k, j, a]) for a in np.nonzero(gx[k, j])[0]]
  add(gent, -max(gap[k, j], 0.0), np.inf)                                 # phi + grad dx >= min(phi, 0) (no extra separation demanded of a slightly penetrating graze)
  add(gent + [(z, M_G)], -np.inf, M_G - gap[k, j])                        # phi + grad dx <= M_G (1 - z)
A = sp.csr_matrix((vals, (rows, cols)), shape=(r, nvar))
cons = LinearConstraint(A, np.array(lo), np.array(hi))
c = np.zeros(nvar)
for k in range(N):
  c[ix(k):ix(k) + nx] += lx[k]; c[iu(k):iu(k) + nu] += lu[k]
c[ix(N):ix(N) + nx] += lN
integ = np.zeros(nvar); integ[iz0:] = 1
Qobj = None
if quad:   # block-diagonal Hessian of the task cost (states, controls, terminal)
  qr, qc, qv = [], [], []
  def addblk(H_, off):
    w_, V_ = np.linalg.eigh(0.5 * (H_ + H_.T))      # convex model: PSD projection of the block
    H_ = (V_ * np.maximum(w_, 0.0)) @ V_.T
    H_[np.abs(H_) < 1e-12] = 0.0
    ii, jj = np.nonzero(H_)
    qr.extend(off + ii); qc.extend(off + jj); qv.extend(H_[ii, jj])
  for k in range(N):
    addblk(hxx[k] + 1e-8 * np.eye(nx), ix(k)); addblk(huu[k] + 1e-8 * np.eye(nu), iu(k))
  addblk(hNN + 1e-8 * np.eye(nx), ix(N))
  Qobj = sp.coo_matrix((qv, (qr, qc)), shape=(nvar, nvar))
  print('Hessian check: nan in hxx/huu/hNN:', int(np.isnan(hxx).sum()), int(np.isnan(huu).sum()), int(np.isnan(hNN).sum()),
        '| min eig before projection: stage x %.3g, stage u %.3g, terminal %.3g' % (
        min(np.linalg.eigvalsh(0.5 * (h + h.T)).min() for h in hxx), min(np.linalg.eigvalsh(0.5 * (h + h.T)).min() for h in huu),
        np.linalg.eigvalsh(0.5 * (hNN + hNN.T)).min()), '| Q nnz', Qobj.nnz, 'nan', int(np.isnan(Qobj.data).sum()), flush=True)
ulb, uub = (np.asarray(b_, float) for b_ in task.u_bounds)
U0 = np.asarray(us)
results = []
for D in deltas:
  lb = np.full(nvar, -np.inf); ub = np.full(nvar, np.inf)
  lb[:iu0] = -0.5; ub[:iu0] = 0.5                                         # generous finite state-step bounds
  lb[0:nx] = 0.0; ub[0:nx] = 0.0                                          # dx_0 = 0
  for k in range(N):
    lb[iu(k):iu(k) + nu] = np.maximum(-D, ulb - U0[k]); ub[iu(k):iu(k) + nu] = np.minimum(D, uub - U0[k])
  lb[ic0:is0] = -10 * M_F; ub[ic0:is0] = 10 * M_F
  lb[is0:iz0] = 0.0; ub[is0:iz0] = M_F
  lb[iz0:] = 0.0; ub[iz0:] = 1.0
  t0 = time.perf_counter()
  if solver == 'gurobipy':
    if Qobj is not None:   # warm start the MIQP from the MILP (linear-objective) LPEC at the same trust radius
      r0 = solve_gurobipy(c, A, np.array(lo), np.array(hi), lb, ub, integ, None, log=f'{outp}_D{D}_milp.grblog')
      if r0.x is None:
        print(f'Delta {D}: branch MILP found no solution ({r0.message})', flush=True); continue
      print(f'  MILP branch choice: {r0.message}', flush=True)
      # Gurobi's MIQP root relaxation stalls in simplex (barrier unsupported for an MIQP root) -> branch set from
      # the MILP, then the convex QP step with those binaries fixed (barrier)
      lbq, ubq = lb.copy(), ub.copy(); zf = np.zeros(nvar - iz0) if nobranch else np.round(r0.x[iz0:]); lbq[iz0:] = zf; ubq[iz0:] = zf
      res = solve_gurobipy(c, A, np.array(lo), np.array(hi), lbq, ubq, np.zeros_like(integ), Qobj, log=f'{outp}_D{D}.grblog')
      if res.x is None:   # numerical trouble in the QP: retry with NumericFocus 3 / homogeneous barrier, else the MILP step
        res = solve_gurobipy(c, A, np.array(lo), np.array(hi), lbq, ubq, np.zeros_like(integ), Qobj, log=f'{outp}_D{D}_retry.grblog',
                             extra=dict(NumericFocus=3, BarHomogeneous=1))
        if res.x is None:
          print(f'  QP failed twice ({res.message}); using the MILP (linear-model) step', flush=True)
          res = r0
    else:
      res = solve_gurobipy(c, A, np.array(lo), np.array(hi), lb, ub, integ, None)
  elif solver == 'gurobi':
    res = solve_gurobi(c, A, np.array(lo), np.array(hi), lb, ub, integ, f'{outp}_D{D}', Qobj)
  else:
    res = milp(c, constraints=cons, integrality=integ, bounds=Bounds(lb, ub), options=dict(time_limit=300, disp=False))
  dt = time.perf_counter() - t0
  if res.x is None:
    print(f'Delta {D}: MILP status {res.status} ({res.message}) in {dt:.1f} s', flush=True); continue
  v = res.x
  du = v[iu0:ic0].reshape(N, nu); dx = v[:iu0].reshape(N + 1, nx); dcf = v[ic0:is0].reshape(N, ncf)
  zs = np.round(v[iz0:]).astype(int)
  U1 = U0 + du
  X1, _ = truem.rollout(task.x_0, U1, 0.0)
  pred = float(c @ v) + (0.5 * float(v @ (Qobj @ v)) if Qobj is not None else 0.0)
  pressed = [bi[b] for b in range(len(bi)) if zs[b] == 1]
  results.append(dict(delta=D, pred=pred, pressed=[(int(a), int(b_)) for a, b_ in pressed], goal_lin_plan=goal(np.asarray(X) + dx),
                      goal_true=goal(X1), time=dt, status=int(res.status)))
  print(f'Delta {D}: solver {getattr(res, "message", "")} {dt:.1f} s, predicted cost change {pred:+.3f}, pressed {len(pressed)}/{len(bi)} {pressed}, '
        f'linearized-plan goal {goal(np.asarray(X) + dx):.4f}, true-law goal of U*+du {goal(X1):.4f} '
        f'(pen end {np.asarray(X1)[-1, 16:19].round(3)})', flush=True)
  np.savez(f'{outp}_D{D}.npz', us=U1, xs=np.asarray(X) + dx, cs=np.asarray(CF) + dcf, pressed=np.array(pressed))
  X1j = jp.asarray(X1)   # rolled variant: U*+du with its true rollout and true-law forces (consistent start)
  CF1 = jax.jit(jax.vmap(lambda x, u: _ts(x, u, jp.asarray(0.0))[1]))(X1j[:-1], jp.asarray(U1))
  np.savez(f'{outp}_D{D}_roll.npz', us=U1, xs=np.asarray(X1), cs=np.asarray(CF1))
json.dump(dict(nbi=len(bi), plan_goal=goal(X), results=results), open(f'{outp}_summary.json', 'w'), indent=1)
