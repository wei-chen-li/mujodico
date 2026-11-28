"""Unit checks for the held goal (diag_tasks.hold + hold_patch).  Run from the repo root with .venv/bin/python."""
import os, sys
os.environ['IPPAS_EXPORT'] = ''
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..', '..', 'handoff_2026-11-25_mech', 'scripts'))
import numpy as np
import mechlib as M
sys.path.insert(0, HERE)
import diag_tasks as DT
import hold_patch
from simtools import sim_true
import witnesses as W
T = M.T
hold_patch.apply()
from mujodico.examples.methods.transcription_lifted_multiple_shooting import LiftedMultipleShootingTranscription as LT
import jax, jax.numpy as jp
ok = True
def check(c, msg):
  global ok; ok &= bool(c); print(('PASS ' if c else 'FAIL ') + msg)
for base, held in (('GripperCubeLift', 'GripperCubeLiftH'), ('GripperCubeLiftM03', 'GripperCubeLiftM03H'), ('GripperCubeStack', 'GripperCubeStackH')):
  for s in (0, 3):
    t0 = T.TASKS[base](s); t1 = T.TASKS[held](s); m0, m1 = t0.model, t1.model
    ci = DT.clock_index(m1); nq0, nv0 = m0.nq, m0.nv
    check((m1.nq, m1.nv, m1.nu) == (nq0 + 1, nv0 + 1, m0.nu) and ci == (nq0, m1.nq + nv0), f'{held} s{s}: dims + clock last ({ci})')
    sel = np.r_[np.arange(nq0), m1.nq + np.arange(nv0)]
    x0 = np.asarray(t1.x_0)
    check(np.allclose(x0[sel], t0.x_0) and x0[ci[0]] == 0 and x0[ci[1]] == 1, f'{held} s{s}: x_0 = base + clock (0, 1)')
    check(np.allclose(np.asarray(t1.Q)[np.ix_(sel, sel)], t0.Q) and np.allclose(np.asarray(t1.Qf)[np.ix_(sel, sel)], t0.Qf)
          and np.asarray(t1.Qf)[ci[0], ci[0]] == 0 and np.asarray(t1.metric_Q)[ci[1], ci[1]] == 0, f'{held} s{s}: Q, Qf, metric_Q = base, clock unscored')
    check(np.allclose(t1.u_offset, t0.u_offset) and np.allclose(t1.u_ref, t0.u_ref) and np.allclose(m1.actuator_biasprm, m0.actuator_biasprm), f'{held} s{s}: servo offsets / u_ref equal')
  wb = 'GripperCubeLift' if 'Lift' in base else base
  us = W.WITNESS[wb](T.TASKS[base](0))
  X0 = sim_true(T.TASKS[base](0), us); X1 = sim_true(T.TASKS[held](0), us)
  err = np.abs(X1[:, sel] - X0).max(); clk = np.abs(X1[:, ci[0]] - np.arange(X1.shape[0]) * m1.opt.timestep).max()
  check(err < 1e-9 and clk < 1e-12 and np.abs(X1[:, ci[1]] - 1).max() < 1e-12, f'{held}: witness true-law rollout identical off the clock (max {err:.1e}), clock = k dt (err {clk:.1e})')
# cost checks
def costs(task, X, U):
  tr = LT(task)
  P = tr.params
  st = jax.vmap(tr.stage_cost, in_axes=(0, 0, None))(jp.asarray(X[:-1]), jp.asarray(np.c_[U, np.zeros((U.shape[0], tr.nw - task.nu))]), P)
  return np.asarray(st), float(tr.terminal_cost(jp.asarray(X[-1]), P)), tr
t0 = T.TASKS['GripperCubeLift'](0); t1 = T.TASKS['GripperCubeLiftH'](0)
us = W.WITNESS['GripperCubeLift'](t0); X0 = sim_true(t0, us); X1 = sim_true(t1, us)
s0, f0, tr0 = costs(t0, X0, us); s1, f1, tr1 = costs(t1, X1, us)
check(not hasattr(tr0, 'hold'), 'no clock -> transcription untouched (identity)')
K = tr1.hold['K']; N = t1.horizon
check(np.allclose(s1[:N - K], s0[:N - K]), f'stages 0..{N-K-1}: identical stage cost')
from mujodico.examples.methods import util
term = lambda x: float(util.state_cost(jp.asarray(t1.Qf), jp.asarray(t1.x_goal), jp.asarray(x), t1.quaternion_w_idxs))
extra = s1[N - K:] - s0[N - K:]
check(np.allclose(extra, [term(X1[k]) / (K + 1) for k in range(N - K, N)]), f'stages {N-K}..{N-1}: + Qf goal cost / {K+1}')
check(np.isclose(f1, term(X1[-1]) / (K + 1) + (f0 - term(X1[-1]))), 'terminal: Qf goal cost / (K+1) (+ margin term unchanged)')
# a held trajectory (pose at goal over the last K+1 states) pays what it paid before; a pass-through earns 1/(K+1)
Xh = X1.copy(); Xh[N - K:] = X1[-1]
tot = lambda X: sum(term(X[k]) for k in range(N - K, N)) / (K + 1) + term(X[-1]) / (K + 1)
check(np.isclose(tot(Xh), term(X1[-1])), f'held goal: total goal cost = old terminal cost ({tot(Xh):.4f} vs {term(X1[-1]):.4f})')
print('witness lift: final goal cost', round(term(X1[-1]), 4), '| held-window goal cost (witness)', round(tot(X1), 4))
print('ALL PASS' if ok else 'SOME FAILED')
