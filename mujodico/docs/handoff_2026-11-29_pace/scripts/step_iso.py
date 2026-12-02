"""Isolate one launch step: E2K3A s1, step 54 -> 55 (A at rest -> 2.17 m/s).  Variants of the SAME step from the saved state."""
import os, sys
exec(open('mujodico/docs/handoff_2026-11-29_pace/scripts/carry_probe.py').read().split('D, lab, task, seeds')[0])
import simtools
from simtools import sim_c
LAB, TASK, S, K = sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4])
us = np.load(os.path.join(os.environ.get('PLANS', 'mujodico/docs/handoff_2026-11-29_pace/results/cpu/plans'), f'{LAB}_{TASK}_{S}.npz'))['us']
t0 = T.TASKS[TASK](S); m0 = t0.model; X = np.asarray(sim_true(t0, us)); xk = X[K]; u = us[K:K + 1]
a = T._qpos_adr(m0, 'cubeA'); va = m0.nq + int(m0.jnt_dofadr[m0.joint('cubeA').id])
def report(name, Xs):
  x1 = Xs[-1]; v = x1[va:va + 3]; dd = mujoco.MjData(T.TASKS[TASK](S).model)
  print(f'{name:48s} A vel after the step {np.linalg.norm(v):5.2f} m/s  ({np.round(v, 2)})  A moved {1e3*np.linalg.norm(x1[a:a+3]-xk[a:a+3]):5.1f} mm', flush=True)
print(f'state k={K}: A pos {np.round(1e3*xk[a:a+3],1)} mm, A speed {np.linalg.norm(xk[va:va+3]):.3f} m/s; recorded k+1 speed {np.linalg.norm(X[K+1, va:va+3]):.2f}', flush=True)
def fresh(mod=None, dt=None):
  simtools._TRUE.clear(); t = T.TASKS[TASK](S); m = t.model
  if mod: mod(m)
  if dt: m.opt.timestep = dt
  return t
def geoms(m, pre): return [i for i in range(m.ngeom) if (mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, i) or '').startswith(pre)]
report('1. reproduce (true law, 1 step)', np.asarray(sim_true(fresh(), u, x0=xk)))
def no_pads(m):
  for n in ('pad0', 'pad1', 'padr0', 'padr1'): m.geom_contype[m.geom(n).id] = 0
report('2a. knockout: pads -> nothing', np.asarray(sim_true(fresh(no_pads), u, x0=xk)))
def no_table(m): m.geom_conaffinity[m.geom('table').id] = 0
report('2b. knockout: table -> nothing', np.asarray(sim_true(fresh(no_table), u, x0=xk)))
def no_block(m): m.geom_conaffinity[m.geom('cubeB').id] = 0
report('2c. knockout: block -> nothing', np.asarray(sim_true(fresh(no_block), u, x0=xk)))
dt = float(m0.opt.timestep)
for n in (2, 5):
  report(f'3. same step as {n} substeps (dt/{n})', np.asarray(sim_true(fresh(dt=dt / n), np.repeat(u, n, 0), x0=xk)))
try:
  report('4. native MuJoCo (sim_c), 1 step', np.asarray(sim_c(fresh(), u, x0=xk)))
  report('4b. native MuJoCo, 10 substeps', np.asarray(sim_c(fresh(dt=dt / 10), np.repeat(u, 10, 0), x0=xk)))
except Exception as e:
  print('sim_c failed:', repr(e)[:200])
def it(m): m.opt.iterations = 200; m.opt.tolerance = 1e-12
report('5. solver iterations 200, tolerance 1e-12', np.asarray(sim_true(fresh(it), u, x0=xk)))
print('solver opts:', 'iterations', m0.opt.iterations, 'ls_iterations', m0.opt.ls_iterations, 'tolerance', m0.opt.tolerance, 'solver', m0.opt.solver, 'cone', m0.opt.cone, flush=True)
