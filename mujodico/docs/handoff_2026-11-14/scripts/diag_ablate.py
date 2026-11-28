"""Ablations for the lifting mechanism on PushSphere2d.
  tail : remove the 1/phi far-field tail of the smoothed Hunt-Crossley normal law
         (compact-support smoothing: zero force and zero gradient beyond ~eps).
  jgrad: stop the gradient of the contact Jacobian J(q) inside the lifted
         integrator x+ = f_integrate(x, u, gamma) (force direction no longer
         informs the pusher position).
"""
import sys, runpy, os
import jax, jax.numpy as jp
from mujodico import mjx
from mujodico.mjx._src import solver_sap_util as U
from mujodico.trajopt._src import transcriptions as T

abl, seed, out = sys.argv[1], sys.argv[2], sys.argv[3]
if abl == 'tail':
  def lsr(x, e):  return jp.where(x <= -e, 0.0, jp.where(x < e, (x + e) ** 2 / (4 * e), x))
  def lsrg(x, e): return jp.where(x <= -e, 0.0, jp.where(x < e, (x + e) / (2 * e), 1.0))
  U.reciprocal_approx_relu = lsr
  U.reciprocal_approx_relu_grad = lsrg
elif abl == 'jgrad':
  def _step_sg(m, x, u, efc_force):
    d = mjx.make_data(m, impl=m.impl)
    d = d.replace(qpos=x[:m.nq], qvel=x[m.nq:m.nq+m.nv], act=x[m.nq+m.nv:], ctrl=u)
    d = mjx.fwd_position(m, d); d = mjx.fwd_velocity(m, d)
    d = mjx.fwd_actuation(m, d); d = mjx.fwd_acceleration(m, d)
    dsg = mjx.make_data(m, impl=m.impl).replace(
        qpos=jax.lax.stop_gradient(x[:m.nq]), qvel=x[m.nq:m.nq+m.nv],
        act=x[m.nq+m.nv:], ctrl=u)
    dsg = mjx.fwd_position(m, dsg)
    J = dsg._impl.efc_J
    d = d.tree_replace({'qfrc_constraint': J.T @ efc_force,
                        '_impl.efc_force': efc_force, 'qacc': None})
    if m.opt.integrator == mjx.IntegratorType.EULER: d = mjx.euler(m, d)
    elif m.opt.integrator == mjx.IntegratorType.IMPLICITFAST: d = mjx.implicit(m, d)
    else: raise NotImplementedError
    return jp.concatenate((d.qpos, d.qvel, d.act))
  T._step_given_efc_force = _step_sg
else:
  raise SystemExit('ablation must be tail or jgrad')
print('ABLATION', abl, flush=True)
sys.argv = ['diag', seed, out]
runpy.run_path(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'diag_pushsphere.py'), run_name='__main__')
