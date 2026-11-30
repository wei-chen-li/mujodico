"""Full LPCC search directly from the original smoothed LMS trajectory."""
import jax
import jax.numpy as jp
import numpy as np

from mujodico import trajopt
from mujodico.examples.methods.transcriptions import _scaled_contact_model
from mujodico.examples.tasks.task import state_cost, control_cost
from mujodico.examples.lms_push_box_baseline import signed_gaps
from mujodico.trajopt._src.stagewise_nlp_model import StagewiseNLPModel


class MosekReciprocalLMS:
  """Preserve reciprocal smoothing and, by default, Hunt--Crossley damping.

  initialize() adds branch auxiliaries to the existing LMS states, controls
  and impulses without changing them or running another warm-start solve.
  The branch bits select the linear/rational regions of the smooth ReLU;
  they are not physical contact/no-contact bits.
  """

  def __init__(self, task, *, contact_law='hunt-crossley'):
    if task.quaternion_addrs:
      raise ValueError('This experiment requires Euclidean states.')
    self.task, self.contact_law = task, contact_law
    self.trans = trans = trajopt.reciprocal_contact_transcription(
        _scaled_contact_model(task, .001), task.u_bounds, contact_law=contact_law,
        planar_normal=task.planar_normal,
        reference_state=None if task.planar_normal is not None else task.x_0)
    self.nw = nw = len(trans.w_bounds[0])
    nx, N, nb, nc = task.nx, task.horizon, trans.nbranches, trans.ncontacts
    self.nlp = StagewiseNLPModel(
        N=N, nx=nx, nu=nw,
        local_cost=lambda x, w, xn, k, p: (
            state_cost(task.Q, task.x_goal, x, ())
            + control_cost(task.R, task.u_ref, w[:task.nu])),
        terminal_cost=lambda x, p: state_cost(task.Qf, task.x_goal, x, ()),
        initial_equality_constraint=lambda x, p: x-task.x_0,
        local_equality_constraint=lambda x, w, xn, k, p: jp.concatenate([
            xn-trans.dynamics(x, w), trans.equality(x, w, xn)]),
        local_inequality_constraint=lambda x, w, xn, k, p: trans.beta(x, w, xn),
        x_bounds=task.x_bounds, u_bounds=trans.w_bounds,
        gauss_newton=False, params=jp.array(0.))
    neq = nx+nb+nc
    self.pairs = np.array([
        (k*(nx+nw)+nx+task.nu+nc+j, nx+k*(neq+nb)+neq+j)
        for k in range(N) for j in range(nb)])
    self._initialize = jax.jit(jax.vmap(trans.initialize))
    self._impulse = jax.jit(jax.vmap(trans.impulse))

  def initialize(self, trajectory):
    gamma = np.asarray(trajectory['cfs'])*self.task.model.opt.timestep
    ws = np.asarray(self._initialize(
        trajectory['xs'][:-1], trajectory['us'], gamma, trajectory['xs'][1:]))
    return self.nlp._pack(np.asarray(trajectory['xs']), ws)

  def metrics(self, z):
    xs, ws = self.nlp._unpack(z)
    c = self.nlp.constraints(z)
    cl, cu = self.nlp.constraint_bounds
    vl, vu = self.nlp.var_bounds
    cols, rows = self.pairs.T
    violation = max(0., np.max(cl-c, initial=0), np.max(c-cu, initial=0),
                    np.max(vl-z, initial=0), np.max(z-vu, initial=0),
                    np.max(abs(np.minimum(z[cols], c[rows])), initial=0))
    if not np.isfinite(z).all() or not np.isfinite(c).all():
      violation = np.inf
    gaps = signed_gaps(self.task, xs)
    force = ws[:, self.task.nu:self.task.nu+self.trans.ncontacts]/self.task.model.opt.timestep
    constitutive_error = ws[:, self.task.nu:self.task.nu+self.trans.ncontacts]-self._impulse(xs[:-1], xs[1:])
    return dict(
        objective=self.nlp.objective(z), mpcc_violation=float(violation),
        impulse_law_error=float(np.max(abs(constitutive_error))),
        touch_stages=int((gaps[:-1] <= .001).sum()),
        weak_touch_stages_1N=int(((gaps[:-1] <= .001) & (force.max(axis=1) <= 1.)).sum()),
        last_second_touch_stages=int((gaps[-21:-1] <= .001).sum()),
        last_second_mean_force_N=float(force[-20:].mean()),
        actual_gap_m=gaps.tolist(), normal_force_N=force[:, 0].tolist())

  def improve(self, z, *, radii=(.001, .01, .05), iterations=500,
              time_limit=30., verbose=False):
    history = []
    for rho in radii:
      before = self.metrics(z)
      result = trajopt.solve_lpcc(self.nlp, z, self.pairs, rho,
                                  time_limit=time_limit, verbose=verbose)
      record = dict(rho=rho, status=result.status, termination=result.termination,
                    linear_objective=result.objective, lower_bound=result.bound,
                    linear_violation=result.violation, accepted=False,
                    objective_before=before['objective'])
      if result.direction is not None:
        active = result.active & (result.alpha > 1e-9)
        record['linear_region_bits'] = active.tolist()
        # An infeasible original iterate requires the LPCC direction as a
        # restoration seed. No intervening homotopy replaces the LMS nominal.
        initial = z if before['mpcc_violation'] <= 1e-6 else z+result.direction
        candidate, info = trajopt.solve_branch(
            self.nlp, initial, self.pairs, active, max_iter=iterations,
            tol=1e-10, feasibility_tol=1e-10, verbose=verbose)
        after = self.metrics(candidate)
        record.update(branch_status=int(info['status']),
                      branch_returned_feasible=info['returned_best_feasible'],
                      objective_after=after['objective'],
                      mpcc_violation=after['mpcc_violation'],
                      impulse_law_error=after['impulse_law_error'],
                      last_second_touch_stages=after['last_second_touch_stages'])
        if (after['mpcc_violation'] <= 1e-6 and after['impulse_law_error'] <= 1e-6
            and after['objective'] < before['objective']-1e-7):
          z, record['accepted'] = candidate, True
      history.append(record)
      print('Reciprocal LPCC:', {k: v for k, v in record.items()
                                 if k != 'linear_region_bits'}, flush=True)
    return z, history
