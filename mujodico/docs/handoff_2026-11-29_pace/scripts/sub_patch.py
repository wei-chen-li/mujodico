"""Sub-stepped LIFTED planning model (2026-11-30, pace session, "option 2": give the optimizer a gradient toward converged physics).

LIFT_SUB=n (>= 2): every PLANNING transcription built on a model at the coarse step (far_field_margin >= 0 marks planning models, as
in ice_patch; the true-law object has none) is replaced by a composite of n physics sub-steps of dt/n per knot:
  * decision layout unchanged: w = [u, cf] per 0.05 s knot (driver / LFDDP / LPEC indexing unchanged); cf is HELD over the n sub-steps;
  * dynamics(x, w)        = n applications of the dt/n lifted step with the same (u, cf);
  * stage_equality(x, w)  = cf - mean_i law_i, law_i = the dt/n contact-law force along the TRUE sub-steps (each sub-step under its own
                            law force, so d eq / d cf = I as the IP requires); impulse consistency:
                            the held force carries the same impulse as the n sub-step law forces);
  * stage_inequality, w_bounds: those of the dt/n transcription (same contacts, same cones);
  * dynamics.true_step    = n sub-steps of the full dt/n law (as TRUE_SUB).
The dt/n model keeps the coarse contact model: every positive solref time constant is floored at 2 * coarse dt (refsafe at dt/n
would otherwise stiffen contacts 4x).  Pair with TRUE_SUB=n (selection law) and JUDGE_FINE=2n (judge).
Requires IPPAS_EXPORT=''.  Apply after the other transcription patches (wraps whatever is installed)."""
import os, copy
import numpy as np

_CACHE = {}


def sub_model(mjmodel, n):
  key = (id(mjmodel), n)
  if key not in _CACHE:
    m = copy.deepcopy(mjmodel); dt = float(m.opt.timestep); tc = 2 * dt
    m.opt.timestep = dt / n
    for nm in ('geom_solref', 'pair_solref', 'jnt_solref', 'dof_solref', 'eq_solref', 'tendon_solref_lim', 'tendon_solref_fri'):
      a = getattr(m, nm, None)
      if a is not None and a.size:
        p = a[:, 0] > 0; a[p, 0] = np.maximum(a[p, 0], tc)
    if m.opt.o_solref[0] > 0: m.opt.o_solref[0] = max(m.opt.o_solref[0], tc)
    _CACHE[key] = m
  return _CACHE[key]


def apply():
  n = int(os.environ.get('LIFT_SUB', '0') or 0)
  if n < 2:
    return
  import jax.numpy as jp
  from mujodico import trajopt
  from mujodico.trajopt._src import transcriptions as _tr
  cur = trajopt.lifted_shooting_transcription
  if getattr(cur, '_lift_sub', None) is not None:
    return
  assert os.environ.get('IPPAS_EXPORT', None) == '', 'sub_patch needs IPPAS_EXPORT=""'
  coarse = float(os.environ.get('LIFT_SUB_DT', '0.05'))

  def lifted_shooting_transcription(mjmodel, *a, **k):
    ffm = k.get('far_field_margin', None)
    if ffm is None or ffm < 0 or abs(float(mjmodel.opt.timestep) - coarse) > 1e-9:
      return cur(mjmodel, *a, **k)
    dyn_b, eq_b, ineq_b, wb = cur(sub_model(mjmodel, n), *a, **k)
    nu = int(mjmodel.nu); ncf = wb[0].size - nu
    ts_b = getattr(dyn_b, 'true_step', None)

    def dynamics(x, w):
      for _ in range(n):
        x = dyn_b(x, w)
      return x

    def stage_equality(x, w, x_next=None, contact_smoothing=None):
      u, cf = w[:nu], w[nu:]
      w0 = jp.concatenate([u, jp.zeros(ncf)])
      acc = jp.zeros(ncf); xi = x
      for i in range(n):
        li = -eq_b(xi, w0, None, contact_smoothing)          # law force at the sub-step state
        acc = acc + li
        if i < n - 1:
          xi = dyn_b(xi, jp.concatenate([u, li]))            # next sub-step under its OWN law force (independent of cf: the
      return cf - acc / n                                    # IP needs d eq / d cf = I) -> cf* = mean law force of the true sub-steps

    if ts_b is not None:
      def true_step(x, u, contact_smoothing=None):
        cf = None
        for _ in range(n):
          x, cf = ts_b(x, u, contact_smoothing)
        return x, cf
      dynamics.true_step = true_step
    print(f'sub_patch: planning model (far-field margin {ffm:.10f}) as {n} sub-steps of {coarse / n} s, cf held, impulse-consistent',
          flush=True)
    return dynamics, stage_equality, ineq_b, wb

  lifted_shooting_transcription._lift_sub = n
  trajopt.lifted_shooting_transcription = lifted_shooting_transcription
  _tr.lifted_shooting_transcription = lifted_shooting_transcription
  print('sub patch:', {'LIFT_SUB': n, 'coarse dt': coarse}, flush=True)
