"""Proposal 4 probe (cube stack): at the first-exploration STRADDLE iterate of a census dump (an_geo 'ever' iteration, its
closest-approach stage ks), roll the iterate's controls out under the TRUE law and grid
   a = jaw closing (both jaw targets moved a x their current opening toward 0, from ks on),
   b = wrist-z target raise (mm, ramped over 10 steps from ks + 3).
True task cost J (the task's Q / Qf / R), cube A lift at T, and the interaction J(a,b) - J(a,0) - J(0,b) + J(0,0).
usage (repo root): probe_cube.py <dir> <label> <Task> <geo json> [seeds]"""
import os, sys, pickle, json
os.environ['JAX_PLATFORMS'] = 'cpu'
H = 'mujodico/docs'
for d_ in ('handoff_2026-11-23_bench/scripts', 'handoff_2026-11-24_pace/scripts', 'handoff_2026-11-22/scripts',
           'handoff_2026-11-14/followup/scripts', 'handoff_2026-11-25_mech/scripts', 'handoff_2026-11-27_diag/scripts',
           'handoff_2026-11-28_fixes/scripts', 'handoff_2026-11-28_r3/scripts', 'handoff_2026-11-29_local/scripts'):
  sys.path.insert(0, os.path.join(H, d_))
import numpy as np
import bench_tasks as T, mech_tasks, diag_tasks, fix_tasks, r3_tasks, loc_tasks  # noqa
from simtools import sim_true
from mujodico.examples.methods import util
D, lab, name, gj = sys.argv[1:5]
geo = {r['seed']: r for r in json.load(open(gj))}
seeds = [int(v) for v in sys.argv[5].split(',')] if len(sys.argv) > 5 else sorted(geo)
A = (0.0, 0.25, 0.5, 0.75, 1.0); B = (0.0, 0.02, 0.04, 0.06, 0.08)
for s in seeds:
  r = geo.get(s)
  if r is None or r['ever'] is None:
    print(f'== s{s}: no straddle'); continue
  recs = [x for x in pickle.load(open(os.path.join(D, f'{lab}_{s}.pkl'), 'rb')) if x['kind'] == 'ip']
  rec = next(x for x in recs if int(x['it']) == int(r['ever']))
  t = T.TASKS[name](s); m = t.model; nu = m.nu
  Q = np.asarray(t.Q); Qf = np.asarray(t.Qf); Rm = np.asarray(t.R); g = np.asarray(t.x_goal); qi = t.quaternion_w_idxs
  def cost(U, X):
    return (sum(float(util.state_cost(Q, g, x, qi)) for x in X[:-1]) + float(util.state_cost(Qf, g, X[-1], qi))
            + float(np.einsum('ti,ij,tj->', U - t.u_ref, Rm, U - t.u_ref)))
  us = np.asarray(rec['W'])[:, :nu].copy(); N = len(us)
  X0 = sim_true(t, us); a = T._qpos_adr(m, 'cubeA'); jl = T._qpos_adr(m, 'jl'); jr = T._qpos_adr(m, 'jr')
  Xi = np.asarray(rec['X'])
  # stage of closest approach in the iterate; probe from there
  ks = None
  for k in range(N):
    pass
  ks = int(sys.argv[6]) if len(sys.argv) > 6 else None
  if ks is None:
    # first stage where the true rollout has both jaws within 8 mm of their iterate positions and the jaws are near the cube
    dpos = np.linalg.norm(X0[:, [jl, jr]] - Xi[:, [jl, jr]], axis=1)
    ks = int(np.argmin(np.abs(X0[:, jl] - 0.0) + np.abs(X0[:, jr] - 0.0) + 10 * dpos))
  ks = min(max(ks, 5), N - 15)
  op = np.array([X0[ks, jl], X0[ks, jr]]); ui = (6, 7)
  J = np.zeros((len(A), len(B))); L = np.zeros_like(J); XY = np.zeros_like(J)
  for i, aa in enumerate(A):
    for j, b in enumerate(B):
      U = us.copy()
      for c, ii in enumerate(ui):
        U[ks:, ii] -= aa * op[c]
      ramp = np.clip((np.arange(N) - (ks + 3)) / 10.0, 0, 1); U[:, 2] += b * ramp
      Y = sim_true(t, U); J[i, j] = cost(U, Y); L[i, j] = 1e3 * (Y[-1, a + 2] - t.x_0[a + 2])
      XY[i, j] = 1e3 * np.linalg.norm(Y[-1, a:a + 2] - t.x_0[a:a + 2])
  I = J - J[:, :1] - J[:1, :] + J[0, 0]
  print(f'== {lab} s{s} straddle it {r["ever"]} ks {ks} (iterate ks {r["ks"]}), jaw opening at ks {np.round(1e3*op,1)} mm; J0 {J[0,0]:.2f}')
  print('   J (rows jaw-close a 0/.25/.5/.75/1, cols wrist-z 0/20/40/60/80 mm):\n' + '\n'.join(' '.join(f'{v:8.2f}' for v in J[i]) for i in range(len(A))))
  print('   A lift @T (mm):\n' + '\n'.join(' '.join(f'{v:6.1f}' for v in L[i]) for i in range(len(A))))
  print(f'   axis-only best dJ: jaw {J[1:,0].min()-J[0,0]:+.2f}  wrist {J[0,1:].min()-J[0,0]:+.2f}  | joint best dJ {J[1:,1:].min()-J[0,0]:+.2f}'
        f'  min interaction {I[1:,1:].min():+.2f}  max lift {L.max():.1f} mm', flush=True)
