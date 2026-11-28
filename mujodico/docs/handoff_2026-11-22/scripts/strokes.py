"""Contact-stroke summary of pushing plans under the true law.
For each saved plan: re-simulate, then per step find pusher-object contacts (MuJoCo CPU collision on the
true states, distance < 2 mm), classify the touched face by the contact normal in the object frame, and
compress into strokes (contiguous steps on the same face).  Also reports the start/end pose and goal.
usage: strokes.py <Task> <plan.npz> [more...]"""
import sys, numpy as np, mujoco
H_ = '/storage/ice1/5/3/gchou3/mujodico-dev/mujodico_transfer_2026-11-24/mujodico-main-dev/mujodico/docs'
sys.path.insert(0, H_ + '/handoff_2026-11-22/scripts'); sys.path.insert(0, H_ + '/handoff_2026-11-14/followup/scripts')
from mujodico.examples.benchmark_ippas import make_task
from mujodico.examples.methods import IppasLiftedMultipleShooting, util
import extra_tasks  # noqa

name = sys.argv[1]
truem = None
for f in sys.argv[2:]:
  seed = int(f.split('_')[-1].split('.')[0])
  task = make_task(name, seed)
  if truem is None:
    truem = IppasLiftedMultipleShooting(task)
  else:
    truem.update(task)
  X, _ = truem.rollout(task.x_0, np.load(f)['us'], 0.0)
  m = task.model; d = mujoco.MjData(m)
  m.opt.timestep = m.opt.timestep
  pid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, 'pusher_geom')
  seq = []
  for k in range(len(X)):
    d.qpos[:] = X[k, :m.nq]; mujoco.mj_forward(m, d)
    lab = '-'
    for i in range(d.ncon):
      c = d.contact[i]
      if pid in (c.geom1, c.geom2) and c.dist < 2e-3:
        other = c.geom2 if c.geom1 == pid else c.geom1
        gname = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, other)
        yaw = X[k, 4]
        nrm = c.frame[:3] * (1 if c.geom1 == pid else -1)       # normal pointing from pusher into object
        R = np.array([[np.cos(yaw), np.sin(yaw)], [-np.sin(yaw), np.cos(yaw)]])
        nl = R @ nrm[:2]                                          # in the object frame
        face = {0: '+x', 1: '+y', 2: '-x', 3: '-y'}[int(np.round(np.arctan2(-nl[1], -nl[0]) / (np.pi / 2))) % 4]
        lab = f'{gname.replace("object_geom", "box").replace("t_", "")}{face}'
        break
    seq.append(lab)
  strokes = []
  for k, s in enumerate(seq):
    if s == '-':
      continue
    if strokes and strokes[-1][0] == s and strokes[-1][2] >= k - 2:
      strokes[-1][2] = k
    else:
      strokes.append([s, k, k])
  g = float(util.state_cost(task.Q, task.x_goal, X[-1], task.quaternion_w_idxs))
  print(f'{f.split("/")[-1]:28s} goal {g:.4f} {"OK " if g < 0.01 else "MISS"} | start (x,y,yaw) {np.round(X[0, 2:5], 2)} '
        f'end {np.round(X[-1, 2:5], 3)} | strokes {len(strokes)}: ' + ' '.join(f'{s}[{a}-{b}]' for s, a, b in strokes))
