"""Why do shelf carries stop low?  usage: carry_probe.py <plans dir> <label> <Task> <seeds,comma>
Per plan (true law): timeline of wrist-z target vs actual, jaw command vs opening, A height, A-wrist slip, held flag, A's
xy position relative to the platform edge; then a probe: raise the wrist-z target by D from the first held step (10-step ramp)."""
import os, sys
H = 'mujodico/docs'
for d in ('handoff_2026-11-23_bench/scripts', 'handoff_2026-11-24_pace/scripts', 'handoff_2026-11-22/scripts', 'handoff_2026-11-14/followup/scripts',
          'handoff_2026-11-25_mech/scripts', 'handoff_2026-11-27_diag/scripts', 'handoff_2026-11-28_fixes/scripts', 'handoff_2026-11-28_r3/scripts',
          'handoff_2026-11-29_local/scripts', 'handoff_2026-11-29_pace/scripts'):
  sys.path.insert(0, os.path.join(H, d))
os.environ['JAX_PLATFORMS'] = 'cpu'
import numpy as np, mujoco
import bench_tasks as T, mech_tasks, diag_tasks, fix_tasks, r3_tasks, loc_tasks, pace_tasks  # noqa
from simtools import sim_true
from mujodico.examples.methods import util
D, lab, task, seeds = sys.argv[1:5]
for s in map(int, seeds.split(',')):
  t = T.TASKS[task](s); m = t.model; us = np.load(os.path.join(D, f'{lab}_{task}_{s}.npz'))['us']
  off = np.asarray(getattr(t, 'u_offset', np.zeros(m.nu)), float)
  Qm, g = np.asarray(t.metric_Q), np.asarray(t.x_goal); met = lambda x: float(util.state_cost(Qm, g, x, t.quaternion_w_idxs))
  a, b = T._qpos_adr(m, 'cubeA'), T._qpos_adr(m, 'cubeB'); wz = T._qpos_adr(m, 'wz'); jl, jr = T._qpos_adr(m, 'jl'), T._qpos_adr(m, 'jr')
  half = m.geom_size[m.geom('cubeB').id][0]
  dd = mujoco.MjData(m); ft = np.zeros(6)
  L = [m.geom(n).id for n in ('pad0', 'pad1')]; R = [m.geom(n).id for n in ('padr0', 'padr1')]; ga = [m.geom('cubeA').id]
  def held(X):
    out = []
    for k in range(X.shape[0]):
      dd.qpos[:] = X[k, :m.nq]; mujoco.mj_kinematics(m, dd)
      gl = min(mujoco.mj_geomDistance(m, dd, i, j, 0.2, ft) for i in L for j in ga)
      gr = min(mujoco.mj_geomDistance(m, dd, i, j, 0.2, ft) for i in R for j in ga)
      out.append(gl < 0.003 and gr < 0.003)
    return np.array(out)
  X = np.asarray(sim_true(t, us)); Hd = held(X); N = us.shape[0]
  pb = X[0, b:b + 2]
  edge = lambda k: 1e3 * (half - np.max(np.abs(X[k, a:a + 2] - pb)))   # > 0: A's centre over the platform
  print(f'== {lab} s{s}: metric@T {met(X[-1]):.4f} held {max(met(x) for x in X[-6:]):.4f} | held steps {Hd.sum()} first {np.argmax(Hd) if Hd.any() else None}')
  print('   k  wzT  wz  | jawT  open | Az  Abot slip | held | A-edge(mm, >0 over) | |u_wz - prev|')
  for k in list(range(0, N, 6)) + [N]:
    kk = min(k, N - 1)
    print(f'  {k:2d} {1e3*(us[kk,2]+off[2]):5.0f} {1e3*X[k,wz]:4.0f} | {1e3*(us[kk,6]+off[6]):4.0f} {1e3*(X[k,jl]+X[k,jr]):4.0f} | '
          f'{1e3*X[k,a+2]:4.0f} {1e3*(X[k,a+2]-0.025):4.0f} {1e3*(X[k,a+2]-X[k,wz]):5.0f} | {"H" if Hd[k] else "."} | {edge(k):6.0f}')
  if Hd.any():
    k0 = int(np.argmax(Hd)); res = []
    for Dz in (0, 0.01, 0.02, 0.03, 0.04, 0.06, 0.08):
      u2 = us.copy(); ramp = np.clip((np.arange(N) - k0) / 10.0, 0, 1); u2[:, 2] += Dz * ramp
      X2 = np.asarray(sim_true(t, u2)); H2 = held(X2)
      res.append(f'+{int(Dz*1e3)}mm: T {met(X2[-1]):.3f} held {max(met(x) for x in X2[-6:]):.3f} maxAz {1e3*X2[:,a+2].max():.0f} heldsteps {H2.sum()} endEdge {edge_ if (edge_ := 1e3*(half-np.max(np.abs(X2[-1,a:a+2]-pb)))) else 0:.0f}')
    print('   probe (raise wrist target from first held step):'); [print('    ', r_) for r_ in res]
