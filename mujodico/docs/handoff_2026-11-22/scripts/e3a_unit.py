"""E3a: explicit-consistency residuals at SAP solutions, on states sampled from saved plans.
usage: e3a_unit.py <Task> <plan_glob> [nsamp]"""
import os, sys, glob, time, json
import numpy as np, jax, jax.numpy as jp
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, '/storage/ice1/5/3/gchou3/mujodico-dev/mujodico_transfer_2026-11-24/mujodico-main-dev/mujodico/docs/handoff_2026-11-14/followup/scripts')
from mujodico import mjx
from mujodico.examples.benchmark_ippas import make_task
import hard_tasks  # noqa
from explicit_lms import ExplicitLMS

name, pg = sys.argv[1], sys.argv[2]
nsamp = int(sys.argv[3]) if len(sys.argv) > 3 else 200
import copy
task = make_task(name, 0)
if os.environ.get('TIGHT'):   # reference SAP solve to tight tolerance (residuals then measure the formulation, not SAP's stop)
  task = copy.copy(task); mm = copy.deepcopy(task.model); mm.opt.tolerance = 1e-13; mm.opt.iterations = 200
  mm.opt.ls_iterations = 100
  object.__setattr__(task, 'model', mm)
B2 = ExplicitLMS(task, variant='B2'); B1 = ExplicitLMS(task, variant='B1')
trans = B2.trans
nu, nq, nv, ncf = B2.nu, B2.nq, B2.nv, B2.ncf
rng = np.random.default_rng(0)
files = sorted(glob.glob(pg))
X, U = [], []
for f in files:
  z = np.load(f); xs, us = z['xs'], z['us']
  idx = rng.choice(len(us), size=max(1, nsamp // len(files)), replace=False)
  X.append(xs[idx]); U.append(us[idx])
X = jp.asarray(np.concatenate(X)); U = jp.asarray(np.concatenate(U))
print(name, 'states', X.shape[0], 'mscale(B1)', B1.mscale)

for mult in (1.0, 0.001):
  eps = jp.asarray(B2.contact_smoothing * mult)
  @jax.jit
  def chk(x, u):
    cf = -trans.stage_equality(x, jp.concatenate([u, jp.zeros(ncf)]), None, eps)   # SAP solution (contact rows)
    xn_true, _ = trans.true_step(x, u, eps)                                          # full law next state
    xn_lms = trans.dynamics(x, jp.concatenate([u, cf]))
    r2 = B2.stage_equality(x, jp.concatenate([u, cf]), None, eps)
    vp = xn_true[nq:nq + nv]
    r1 = B1.stage_equality(x, jp.concatenate([u, vp]), None, eps)
    xn_b1 = B1.dynamics(x, jp.concatenate([u, vp]))
    # B2's own v+ vs the LMS dynamics' v+
    ctx, _ = B2._ctx_at(x, u, eps)
    v2 = B2._vplus_b2(ctx, cf)
    return (jp.abs(r2).max(), jp.abs(cf).max(), jp.abs(r1).max(), jp.abs(xn_b1 - xn_true).max(),
            jp.abs(xn_lms - xn_true).max(), jp.abs(v2 - xn_lms[nq:nq + nv]).max())
  out = [np.asarray(o) for o in jax.vmap(chk)(X, U)]
  r2, cfm, r1, db1, dlms, dv2 = out
  free = dlms < 1e-9    # states where no non-contact (limit) row is active
  print(f'   states without an active limit row: {free.sum()}/{free.size}; there B2 resid max {r2[free].max():.2e}, B1 resid max {r1[free].max():.2e}; with limits B1 resid max {r1[~free].max() if (~free).any() else 0:.2e}')
  print(f'mult {mult}: B2 resid max {r2.max():.2e} med {np.median(r2):.2e} (|cf| max {cfm.max():.2e}) | '
        f'B1 resid max {r1.max():.2e} med {np.median(r1):.2e} | B1 next-state vs true {db1.max():.2e} | '
        f'LMS next-state vs true {dlms.max():.2e} (limit rows) | B2 v+ vs LMS dyn v+ {dv2.max():.2e}')
  # residuals with the SAP solve tightened: compare to SAP tolerance by re-evaluating at the B2 fixed point
