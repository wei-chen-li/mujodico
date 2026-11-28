"""Per plan: (1) mid-horizon pinch / press-down summary; (2) J(delta) = true task cost when a uniform wrist-z command offset delta is
added to steps >= kp (plateau test); (3) slow-lift counterfactual from kp (best kp over a few)."""
import os, sys
R = '/storage/ice1/5/3/gchou3/mujodico-dev/mujodico_transfer_2026-11-24/mujodico-main-dev/mujodico/docs'
sys.path.insert(0, R + '/handoff_2026-11-25_mech/scripts')
import numpy as np, mujoco
import mechlib as M
sys.path.insert(0, R + '/handoff_2026-11-27_diag/scripts'); import diag_tasks  # noqa
sys.path.insert(0, R + '/handoff_2026-11-28_fixes/scripts'); import fix_tasks  # noqa
from simtools import sim_true
from mujodico.examples.methods import util
T = M.T
d, lab, task, seeds = sys.argv[1], sys.argv[2], sys.argv[3], [int(v) for v in sys.argv[4].split(',')]
for s in seeds:
  t = T.TASKS[task](s); m = t.model; off = t.u_offset; dd = mujoco.MjData(m); ft = np.zeros(6); bar = m.geom('bar').id
  tips = {n: [g for g in range(m.ngeom) if m.body(int(m.geom_bodyid[g])).name == n and (m.geom_contype[g] or m.geom_conaffinity[g])] for n in ('ff_tip', 'mf_tip', 'rf_tip', 'th_tip')}
  Q = np.asarray(t.Q); Qf = np.asarray(t.Qf); Rm = np.asarray(t.R); g = np.asarray(t.x_goal); qi = t.quaternion_w_idxs
  Qm = np.asarray(getattr(t, 'metric_Q', t.Q))
  def cost(U, X):
    c = sum(float(util.state_cost(Q, g, x, qi)) for x in X[:-1]) + float(util.state_cost(Qf, g, X[-1], qi))
    return c + float(np.einsum('ti,ij,tj->', U - t.u_ref, Rm, U - t.u_ref))
  met = lambda x: float(util.state_cost(Qm, g, x, qi))
  us = np.load(os.path.join(d, f'{lab}_{task}_{s}.npz'))['us']; X = sim_true(t, us); N = len(us)
  a = m.joint('bar').qposadr[0]; w = m.joint('wx').qposadr[0]; z0 = X[0, a + 2]
  pin = []
  for k in range(N):
    dd.qpos[:] = X[k, :m.nq]; mujoco.mj_kinematics(m, dd)
    G = {n: 1e3 * min(mujoco.mj_geomDistance(m, dd, gg, bar, 0.5, ft) for gg in gs) for n, gs in tips.items()}
    pin.append(G['th_tip'] < 2 and min(G['ff_tip'], G['mf_tip'], G['rf_tip']) < 2)
  pin = np.array(pin); kpin = int(np.argmax(pin)) if pin.any() else -1
  press = 1e3 * ((us[:, 2] + off[2]) - X[1:, w + 2])
  print(f'== {lab} s{s}: metric@T {met(X[-1]):.3f}; thumb+finger pinch steps {pin.sum()}/{N} (first k {kpin}); '
        f'median wrist z cmd-actual over pinch {np.median(press[pin]) if pin.any() else float("nan"):.0f} mm; J(plan) {cost(us, X):.1f}', flush=True)
  if kpin < 0:
    continue
  kp = min(max(kpin + 3, 5), N - 30)
  line = []
  for dl in (0.0, 0.01, 0.02, 0.03, 0.04, 0.05, 0.06, 0.08, 0.10, 0.12):
    U = us.copy(); U[kp:, 2] += dl; Y = sim_true(t, U)
    line.append(f'{1e3*dl:.0f}:{cost(U, Y):.1f}/z{1e3*(Y[-1,a+2]-z0):.0f}')
  print('   J(delta mm): ' + ' '.join(line), flush=True)
  best = None
  for kk in sorted(set([kp, min(kp + 10, N - 30), max(5, N - 45)])):
    base = us[kk - 1].copy(); base[:3] = X[kk, w:w + 3] - off[:3]
    U = list(us[:kk]); L = min(25, N - kk - 5)
    for i in range(1, L + 1):
      u = base.copy(); u[2] += 0.10 * i / L; U.append(u)
    U = np.array(U + [U[-1]] * (N - len(U)))
    Y = sim_true(t, U); Yh = sim_true(t, np.repeat(U[-1:], 10, 0), x0=Y[-1])
    r = (met(Y[-1]), max(met(x) for x in Y[-6:]), 1e3 * (Yh[-1, a + 2] - z0), kk)
    print(f'   slow lift from k {kk}: metric@T {r[0]:.3f} held5 {r[1]:.3f} bar z after +10 hold {r[2]:.0f} mm', flush=True)
