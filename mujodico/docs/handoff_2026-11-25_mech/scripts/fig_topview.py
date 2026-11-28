"""Top view (object frame, object at the origin) of where the two jaws' pads are at the END of the plan, for successive
lifted-IP iterates of the first exploration.  One panel per (dump, Task, seed).  The pad circles are the pad spheres
(r 6 mm) of the left / right jaw (the two spheres of a jaw coincide in top view when the wrist is upright).
usage: fig_topview.py <out.png> <dump.pkl>:<Task>:<seed>:<title> [...]"""
import sys, pickle
import numpy as np, mujoco
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
import mechlib as M

out = sys.argv[1]; specs = [s.split(':') for s in sys.argv[2:]]
fig, axs = plt.subplots(1, len(specs), figsize=(5.2 * len(specs), 5.4), squeeze=False)
for ax, (path, name, seed, title) in zip(axs[0], specs):
  seed = int(seed); t = M.T.TASKS[name](seed); m = t.model; nq = m.nq
  d = mujoco.MjData(m); ob = m.body('cubeA').id
  ids = [m.geom(n).id for n in ('pad0', 'padr0')]
  recs = [r for r in pickle.load(open(path, 'rb')) if r['kind'] == 'ip']
  first = []
  for r in recs:                       # first exploration only (iteration counter restarts in later excursions)
    if first and int(r['it']) <= int(first[-1]['it']): break
    first.append(r)
  cm = plt.get_cmap('viridis')
  if 'apsule' in name:
    ax.add_patch(plt.Circle((0, 0), 25, fc='#e9b9b3', ec='k', lw=1.2, zorder=1))
  else:
    ax.add_patch(plt.Rectangle((-25, -25), 50, 50, fc='#e9b9b3', ec='k', lw=1.2, zorder=1))
  PL, PR = [], []
  for i, r in enumerate(first):
    x = r['X'][-1]; d.qpos[:] = x[:nq]; mujoco.mj_kinematics(m, d)
    R = d.xmat[ob].reshape(3, 3); c = d.xpos[ob]
    pl, pr = (1e3 * (R.T @ (d.geom_xpos[g] - c)) for g in ids)
    col = cm(i / max(len(first) - 1, 1))
    for p_, mk in ((pl, 'L'), (pr, 'R')):
      ax.add_patch(plt.Circle((p_[0], p_[1]), 6, fc=col, ec='k', lw=0.4, alpha=0.85, zorder=3))
    ax.plot([pl[0], pr[0]], [pl[1], pr[1]], '-', color=col, lw=0.8, alpha=0.7, zorder=2)
    PL.append(pl); PR.append(pr)
  PL, PR = np.array(PL), np.array(PR)
  ax.plot(PL[:, 0], PL[:, 1], 'k:', lw=0.8); ax.plot(PR[:, 0], PR[:, 1], 'k:', lw=0.8)
  ax.annotate('left jaw', PL[0, :2], textcoords='offset points', xytext=(6, 6), fontsize=8)
  ax.annotate('right jaw', PR[0, :2], textcoords='offset points', xytext=(6, 6), fontsize=8)
  ax.set_aspect('equal'); ax.set_xlim(-110, 110); ax.set_ylim(-110, 110)
  ax.set_title(f'{title}\nIP iterates {int(first[0]["it"])}..{int(first[-1]["it"])} (dark -> light), end-of-plan pad positions', fontsize=9)
  ax.set_xlabel('object frame x (mm)'); ax.set_ylabel('object frame y (mm)'); ax.grid(alpha=0.3)
fig.tight_layout(); fig.savefig(out, dpi=110); print('wrote', out)
