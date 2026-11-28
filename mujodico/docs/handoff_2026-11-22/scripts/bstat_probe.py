"""First-order B-stationarity probe of returned plans (exact true-law trajectories).

For a saved plan u, simulate X under the true law and, per stage k and contact j:
  gap_kj   = signed distance of the contact pair (MJX efc_pos of the contact's first force row)
  n_kj     = true-law normal force (pyramidal: sum of its edge forces; elliptic/frictionless: first component)
Biactive: gap < GAP_TOL and n < F_TOL (touching, carrying no force): the only indices where the
complementarity has a branch choice (LPEC / branch step territory).  At a non-degenerate point (no
biactive index) the rigid MPCC is locally smooth and a converged point is B-stationary.

Multiplier sign test at biactive indices: costate lam_{k+1} from a DDP backward pass of the task cost
(barrier off) along X, linearized with the planning law at the finest smoothing; the reduced gradient of
the cost-to-go w.r.t. the lifted force components is g_k = f_cf(x_k, u_k, cf_k)^T lam_{k+1}.  A clearly
negative g on a force component of a biactive contact = pressing there lowers the cost to first order
(negative multiplier on lambda >= 0 at a biactive index => not strongly stationary; under MPEC-LICQ not
B-stationary): an LPEC would find a descent branch there.
Scale: compared with the largest control gradient |dJ/du_k| along the trajectory.
usage: bstat_probe.py <Task> <plan.npz> [more plans...]"""
import sys, numpy as np
H_ = '/storage/ice1/5/3/gchou3/mujodico-dev/mujodico_transfer_2026-11-24/mujodico-main-dev/mujodico/docs'
sys.path.insert(0, H_ + '/handoff_2026-11-22/scripts'); sys.path.insert(0, H_ + '/handoff_2026-11-14/followup/scripts')
import jax, jax.numpy as jp
from mujodico.examples.benchmark_ippas import make_task
from mujodico.examples.methods import IppasLiftedMultipleShooting, util
from mujodico.trajopt._src import transcriptions as trx
import hard_tasks, extra_tasks  # noqa
from reloc_lms import LMS_KW
from lfddp import LFDDP

GAP_TOL, F_TOL = 1e-3, 1e-6
name = sys.argv[1]; plans = sys.argv[2:]
task = make_task(name, int(plans[0].split('_')[-1].split('.')[0]))
lms = IppasLiftedMultipleShooting(task, smoothing_schedule=[dict(smoothing=1.0, iters=10, hess=[1, 0, 0])], max_iter=10, **LMS_KW)
truem = IppasLiftedMultipleShooting(task)
S = LFDDP(task, lms)
trans = lms.transcription
nu, ncf, N, nq = S.nu, S.ncf, S.N, task.model.nq
mm = trx.mjx.put_model(task.model, impl='jax', contact_approximation=task.contact_approx, contact_smoothing=task.contact_smoothing)
cf_addr, contacts = trx._extract_contact_indices(mm)
d0 = trx.mjx.make_data(mm, impl=mm.impl)
first = np.array([c.cf_index for c in contacts])
gap_fn = jax.jit(jax.vmap(lambda x: trx.mjx.fwd_position(mm, d0.replace(qpos=x[:nq]))._impl.efc_pos[cf_addr][first]))
_ts = truem.transcription.true_step
true_cf = jax.jit(jax.vmap(lambda x, u: _ts(x, u, jp.asarray(0.0))[1]))
fcf = jax.jit(jax.vmap(lambda x, u, c: jax.jacfwd(lambda c_: trans.dynamics(x, jp.concatenate([u, c_])))(c)))
eps_min = jp.asarray(S.base * 1e-3)
for f in plans:
  seed = int(f.split('_')[-1].split('.')[0])
  task = make_task(name, seed); lms.update(task); truem.update(task)
  us = jp.asarray(np.load(f)['us'])
  X, _ = truem.rollout(task.x_0, np.asarray(us), 0.0); X = jp.asarray(X)
  g = float(util.state_cost(getattr(task, 'metric_Q', task.Q), task.x_goal, np.asarray(X[-1]), task.quaternion_w_idxs))
  gaps = np.asarray(gap_fn(X[:-1]))                       # (N, ncontact)
  cft = np.asarray(true_cf(X[:-1], us))                    # true-law contact forces (N, ncf)
  n = cft @ np.asarray(S.G).T                              # normal force per contact
  bi = (gaps < GAP_TOL) & (n < F_TOL)
  act = n >= F_TOL
  near = (gaps < 5e-3) & (n < F_TOL)                        # inactive but within 5 mm (branch candidates nearby)
  ming = np.where(n < F_TOL, gaps, np.inf).min(0)           # per contact: closest approach while inactive
  # costate along X: planning law at the finest smoothing, task cost only (barrier off)
  C = S._forces(X[:-1], us, eps_min)
  P = trans.params
  L = S._lin(X, us, C, eps_min, P, jp.zeros((N, task.nx)), jp.asarray(0.0))
  k_, K_, d1, d2, ok, lam = S._bwd(L, us, jp.asarray(1e-6))
  lam = np.asarray(lam)                                    # lam[k] = dV/dx_{k+1} (+ gap term)
  Fc = np.asarray(fcf(X[:-1], us, C))                      # (N, nx, ncf)
  gcf = np.einsum('kxc,kx->kc', Fc, lam)                   # dJ/dcf_k
  gu = np.abs(np.asarray(L[4])).max()                      # largest |dJ/du| (task + penalties)
  neg = []
  for kk, jj in zip(*np.nonzero(bi)):
    c = contacts[jj]
    rows = range(c.cf_index, c.cf_index + (2 * (c.dim - 1) if c.type == trx._Contact.Type.PYRAMIDAL else 1))
    gmin = min(gcf[kk, r] for r in rows)
    if gmin < -1e-3 * gu:
      neg.append((kk, jj, gmin / gu))
  neg.sort(key=lambda t: t[2])
  ncon = gaps.shape[1]
  print(f'{f.split("/")[-1]}: goal {g:.4f} | contacts {ncon} x {N} steps: active {int(act.sum())}, biactive {int(bi.sum())} '
        f'(at {len(set(np.nonzero(bi)[0]))} steps, {len(set(np.nonzero(bi)[1]))} contacts) | '
        f'biactive with a descent branch (dJ/dcf < -1e-3 max|dJ/du|): {len(neg)}'
        + (f'; strongest {[(int(a), int(b), round(float(c), 3)) for a, b, c in neg[:4]]} (step, contact, ratio)' if neg else '')
        + f' | inactive within 5 mm: {int(near.sum())} | never-active contacts: {int((~act.any(0)).sum())}/{ncon}, '
        f'their closest approach (mm): {np.round(1e3 * ming[~act.any(0)], 1).tolist()[:8]}')
