"""Cone-interior parametrization of the lifted friction impulse (squash) on FingersSphere2d / any task.
   w' = [u, (gamma_n, b1, b2) per contact],  gamma_t = mu * gamma_n * b / sqrt(1 + |b|^2)
   -> no cone inequality at all; lifted forces are always inside the friction cone.
usage: fingers_cone.py <Task> <seed> <mode: squash|squash_farcap|farcap|base> <iters>"""
import sys, numpy as np, jax, jax.numpy as jp
from mujodico import mjx
from mujodico.mjx._src import solver_sap_util as U
from mujodico.examples.benchmark_ippas import make_task
from mujodico.examples.methods import IppasLiftedMultipleShooting, util
from mujodico.trajopt._src.transcriptions import _extract_contact_indices, _Contact
from mujodico.trajopt._src.fatrop_ref import ippas

name, seed, mode, iters = sys.argv[1], int(sys.argv[2]), sys.argv[3], int(sys.argv[4])
if 'farcap' in mode:
    _orig, _orig_g = U.hunt_crossley_normal_impulse, U.hunt_crossley_normal_impulse_grad
    def hc_farcap(vn, phi0, dt, k, d, contact_smoothing, bounce_speed_tol, next_step=True):
        tau = jp.where(contact_smoothing > 0, 1.0 * dt, 0.0); ts = (dt + tau) if next_step else tau
        eps1 = jp.sqrt(4 * contact_smoothing * ts / (k * dt))
        return jp.where(phi0 > 0, dt * k * U.reciprocal_approx_relu(-phi0, eps1), _orig(vn, phi0, dt, k, d, contact_smoothing, bounce_speed_tol, next_step))
    def hc_farcap_g(vn, phi0, dt, k, d, contact_smoothing, bounce_speed_tol, next_step=True):
        return jp.where(phi0 > 0, 0.0, _orig_g(vn, phi0, dt, k, d, contact_smoothing, bounce_speed_tol, next_step))
    U.hunt_crossley_normal_impulse, U.hunt_crossley_normal_impulse_grad = hc_farcap, hc_farcap_g

task = make_task(name, seed)

class Squash(IppasLiftedMultipleShooting):
    def _make_solver(self):
        trans = self.transcription; nu = self._nu
        model = mjx.put_model(task.model, impl='jax', contact_approximation=task.contact_approx, contact_smoothing=trans.contact_smoothing)
        _, contacts = _extract_contact_indices(model)
        assert all(c.type == _Contact.Type.ELLIPTIC for c in contacts), 'squash needs elliptic contacts'
        def cf_from_w(w):
            cf = jp.zeros(trans.nw - nu)
            for c in contacts:
                gn = w[nu + c.cf_index]; b = w[nu + c.cf_index + 1: nu + c.cf_index + c.dim]
                cf = cf.at[c.cf_index].set(gn)
                cf = cf.at[c.cf_index + 1: c.cf_index + c.dim].set(jp.asarray(c.friction) * gn * b / jp.sqrt(1.0 + b @ b))
            return cf
        full = lambda x, w: jp.concatenate([w[:nu], cf_from_w(w)])
        dyn0, eq0 = trans.dynamics, trans.stage_equality
        trans.dynamics = lambda x, w: dyn0(x, full(x, w))
        trans.stage_equality = lambda x, w, x_next=None: eq0(x, full(x, w), x_next) if x_next is not None else eq0(x, full(x, w))
        trans.stage_inequality = lambda x, w: jp.zeros(0)
        lb, ub = trans.w_bounds
        lb, ub = lb.copy(), ub.copy()
        for c in contacts:
            lb[nu + c.cf_index + 1: nu + c.cf_index + c.dim] = -np.inf; ub[nu + c.cf_index + 1: nu + c.cf_index + c.dim] = np.inf
        trans.w_bounds = (lb, ub)
        return super()._make_solver()

cls = Squash if 'squash' in mode else IppasLiftedMultipleShooting
method = cls(task, max_iter=iters, record_trace=True, condense_contact=('squash' not in mode), gauss_newton=('exact' not in mode))
trans = method.transcription; nu = task.nu; nq, nv = task.model.nq, task.model.nv
S = method.solver.solve(method._params(), task.xs_init, np.concatenate([task.us_init, np.zeros((trans.N, trans.nw - nu))], 1), max_iter=iters)
summ = ippas.IpPasSolver.summarize(S); tr = summ['trace']
xs = np.asarray(S.cur.x); w = np.asarray(S.cur.w)
ge = float(util.state_cost(task.Q, task.x_goal, xs[-1], task.quaternion_w_idxs))
f_contact = jax.jit(jax.vmap(lambda x, w: w[nu:] - trans.stage_equality(x, w)))
eq = np.asarray(jax.vmap(lambda x, w: trans.stage_equality(x, w))(jp.asarray(xs[:-1]), jp.asarray(w)))
qi = np.flatnonzero(np.diag(task.Q)[:nq] > 0)
print(f'RESULT {name} seed={seed} mode={mode}: status={summ["status"]} it={summ["iterations"]} resto={summ["n_restorations"]} goal_err={ge:.4f} obj_T={np.round(xs[-1, qi], 3)} max|consistency resid|={np.abs(eq).max():.3f} final inf_pr={tr[-1,3]:.2e} inf_du={tr[-1,4]:.2e} min inf_pr={tr[:,3].min():.2e}', flush=True)
print(ippas.IpPasSolver.format_trace(tr[-8:]))
