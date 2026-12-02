"""What does a stalled plan do?  (2026-11-30, test 3)  For stored plans: true-law rollout; per joint group, the share of the task metric
(metric_Q masked to the group) at the start and at the end; the tool's height and the number of hand-tool contacts over time; each
target joint's displacement.  usage: stall_diag.py plan.npz:task:seed ..."""
import os, sys
D = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..')
for p in ('handoff_2026-11-23_bench/scripts', 'handoff_2026-11-25_mech/scripts', 'handoff_2026-11-27_diag/scripts',
          'handoff_2026-11-28_fixes/scripts', 'handoff_2026-11-29_tools/scripts', 'handoff_2026-11-30_allegro/scripts'):
  sys.path.insert(0, os.path.join(D, p))
import numpy as np, mujoco
import bench_tasks as T, mech_tasks, diag_tasks, fix_tasks, tool_tasks
from simtools import sim_true, metric
from mujodico.examples.methods import util

for spec in sys.argv[1:]:
  f, task, s = spec.split(':'); s = int(s)
  t = T.TASKS[task](s); m = t.model; d = mujoco.MjData(m)
  us = np.load(f)['us']; X = np.asarray(sim_true(t, us)); N = len(X) - 1
  MQ = np.asarray(getattr(t, 'metric_Q', t.Q)); g = np.asarray(t.x_goal); qw = t.quaternion_w_idxs
  act = sorted({int(m.actuator_trnid[a, 0]) for a in range(m.nu)})
  grp = {'robot': []}
  for j in range(m.njnt):
    qa, va = int(m.jnt_qposadr[j]), m.nq + int(m.jnt_dofadr[j])
    nq_, nv_ = {0: (7, 6), 1: (4, 3), 2: (1, 1), 3: (1, 1)}[int(m.jnt_type[j])]
    idx = list(range(qa, qa + nq_)) + list(range(va, va + nv_))
    (grp['robot'].extend(idx) if j in act else grp.setdefault(m.joint(j).name, []).extend(idx))
  def part(x, idx):
    mk = np.zeros(len(x)); mk[idx] = 1; return float(util.state_cost(MQ * np.outer(mk, mk), g, x, qw))
  print(f'== {os.path.basename(f)}  task {task} s{s}: metric start {metric(t, X[0]):.4f} end {metric(t, X[-1]):.4f}')
  print('   metric share by group (start -> end): ' + ', '.join(f'{k} {part(X[0], v):.3f}->{part(X[-1], v):.3f}' for k, v in grp.items() if part(X[0], v) + part(X[-1], v) > 1e-4))
  free = [j for j in range(m.njnt) if int(m.jnt_type[j]) == 0]
  rb = {int(m.jnt_bodyid[j]) for j in act}
  # robot bodies = bodies whose ancestors include an actuated joint's body
  def is_robot(b):
    while b > 0:
      if b in rb: return True
      b = int(m.body_parentid[b])
    return False
  for j in free:
    tb = int(m.jnt_bodyid[j]); qa = int(m.jnt_qposadr[j])
    held, z = [], []
    for k in range(0, N + 1, max(1, N // 30)):
      d.qpos[:] = X[k, :m.nq]; mujoco.mj_forward(m, d)
      n = 0
      for c in d.contact[:d.ncon]:
        b1, b2 = int(m.geom_bodyid[c.geom1]), int(m.geom_bodyid[c.geom2])
        if (b1 == tb and is_robot(b2)) or (b2 == tb and is_robot(b1)):
          n += 1
      held.append(n); z.append(X[k, qa + 2])
    print(f'   {m.joint(j).name}: hand contacts over time (30 samples) {held}')
    print(f'   {m.joint(j).name}: z mm start {1e3 * z[0]:.0f} max {1e3 * max(z):.0f} end {1e3 * z[-1]:.0f} (goal {1e3 * g[qa + 2]:.0f}); '
          f'xy end {np.round(1e3 * X[-1, qa:qa + 2]).astype(int)} goal {np.round(1e3 * g[qa:qa + 2]).astype(int)}')
  for j in range(m.njnt):
    if int(m.jnt_type[j]) in (2, 3) and j not in act and m.joint(j).name != 'clock':
      qa = int(m.jnt_qposadr[j])
      print(f'   target {m.joint(j).name}: start {X[0, qa]:+.4f} end {X[-1, qa]:+.4f} goal {g[qa]:+.4f}  (max |moved| {np.abs(X[:, qa] - X[0, qa]).max():.4f})')
