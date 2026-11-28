"""Variants on the failing knob seeds: bounded far field ('farcap'), 400 iterations, exact Hessian.
farcap: outside contact (phi0 > 0) the smoothed Hunt-Crossley impulse keeps only the 1/phi tail
        eps*tau/phi with NO velocity extrapolation and NO velocity amplification."""
import sys, json, numpy as np, jax.numpy as jp
from mujodico.mjx._src import solver_sap_util as U
from mujodico.examples.benchmark_ippas import run

_orig, _orig_g = U.hunt_crossley_normal_impulse, U.hunt_crossley_normal_impulse_grad
def hc_farcap(vn, phi0, dt, k, d, contact_smoothing, bounce_speed_tol, next_step=True):
    tau = jp.where(contact_smoothing > 0, 1.0 * dt, 0.0)
    time_scale = (dt + tau) if next_step else (tau)
    eps1 = jp.sqrt(4 * contact_smoothing * time_scale / (k * dt))
    far = dt * k * d * U.reciprocal_approx_relu(-phi0, eps1) * (1 / d)
    return jp.where(phi0 > 0, far, _orig(vn, phi0, dt, k, d, contact_smoothing, bounce_speed_tol, next_step))
def hc_farcap_grad(vn, phi0, dt, k, d, contact_smoothing, bounce_speed_tol, next_step=True):
    return jp.where(phi0 > 0, 0.0, _orig_g(vn, phi0, dt, k, d, contact_smoothing, bounce_speed_tol, next_step))

fails = [2, 5, 6, 10, 21, 24, 27, 31, 33, 35]
out = sys.argv[1]
def report(name, rows, n):
    st = {}
    for r in rows: st[r['status']] = st.get(r['status'], 0) + 1
    line = f'VARIANT {name}: success {sum(r["goal_error"] < 0.01 for r in rows)}/{n} statuses={st} goal=' + ' '.join(f"{r['goal_error']:.3f}" for r in rows)
    print(line, flush=True); open(out, 'a').write(line + '\n')
which = sys.argv[2] if len(sys.argv) > 2 else 'all'
if which in ('all', 'farcap'):
    U.hunt_crossley_normal_impulse, U.hunt_crossley_normal_impulse_grad = hc_farcap, hc_farcap_grad
    report('farcap knob failing seeds', run('PushSquareKnobTable', fails, 150, {}), len(fails))
    report('farcap knob seeds 0:10', run('PushSquareKnobTable', list(range(10)), 150, {}), 10)
    report('farcap PushSphere2d seeds 0:5', run('PushSphere2d', list(range(5)), 150, {}), 5)
    report('farcap FingersSphere2d', run('FingersSphere2d', [0], 150, {}), 1)
    U.hunt_crossley_normal_impulse, U.hunt_crossley_normal_impulse_grad = _orig, _orig_g
if which in ('all', 'long'):
    report('default 400 iters', run('PushSquareKnobTable', fails, 400, {}), len(fails))
if which in ('all', 'exact'):
    report('exact Lagrangian Hessian', run('PushSquareKnobTable', fails, 150, {'gauss_newton': False}), len(fails))
