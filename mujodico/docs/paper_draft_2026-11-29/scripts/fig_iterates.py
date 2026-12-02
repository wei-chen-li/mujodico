"""Top view, in the object frame, of the pad positions at the END of the plan over the first-exploration IP iterates.
One panel per spec.  usage: fig_iterates.py out.pdf  <dump.pkl>:<Task>:<seed>:<title> ..."""
import sys, os, pickle
os.environ.setdefault('JAX_PLATFORMS', 'cpu')
D = '/storage/ice1/5/3/gchou3/mujodico-dev/mujodico_transfer_2026-11-24/mujodico-main-dev/mujodico/docs'
sys.path.insert(0, D + '/handoff_2026-11-25_mech/scripts')
import numpy as np, mujoco
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
import mechlib as M
plt.rcParams.update({'font.size': 8, 'font.family': 'serif', 'axes.linewidth': 0.6})

out = sys.argv[1]; specs = [s.split(':') for s in sys.argv[2:]]
fig, axs = plt.subplots(1, len(specs), figsize=(1.75 * len(specs), 2.05), squeeze=False)
cm = plt.get_cmap('viridis')
for ax, (path, name, seed, title) in zip(axs[0], specs):
  seed = int(seed); t = M.T.TASKS[name](seed); m = t.model; nq = m.nq
  d = mujoco.MjData(m); ob = m.body('cubeA').id
  ids = [m.geom(n).id for n in ('pad0', 'padr0')]
  recs = [r for r in pickle.load(open(path, 'rb')) if r['kind'] == 'ip']
  first = []
  for r in recs:
    if first and int(r['it']) <= int(first[-1]['it']): break
    first.append(r)
  if 'apsule' in name:
    ax.add_patch(plt.Circle((0, 0), 25, fc='#f2c6bf', ec='k', lw=0.8, zorder=1))
  else:
    ax.add_patch(plt.Rectangle((-25, -25), 50, 50, fc='#f2c6bf', ec='k', lw=0.8, zorder=1))
  PL, PR = [], []
  n = len(first)
  for i, r in enumerate(first):
    x = r['X'][-1]; d.qpos[:] = x[:nq]; mujoco.mj_kinematics(m, d)
    R = d.xmat[ob].reshape(3, 3); c = d.xpos[ob]
    pl, pr = (1e3 * (R.T @ (d.geom_xpos[g] - c)) for g in ids)
    PL.append(pl); PR.append(pr)
  PL, PR = np.array(PL), np.array(PR)
  for P in (PL, PR):
    ax.plot(P[:, 0], P[:, 1], '-', color='0.55', lw=0.5, zorder=2)
    ax.scatter(P[:, 0], P[:, 1], c=np.arange(n) / max(n - 1, 1), cmap=cm, s=9, lw=0.2, ec='k', zorder=3)
  for P, lab in ((PL, 'L'), (PR, 'R')):
    ax.add_patch(plt.Circle(P[-1, :2], 6, fc='none', ec='#c0392b', lw=1.0, zorder=4))
    ax.annotate(lab, P[0, :2], textcoords='offset points', xytext=(3, 3), fontsize=7)
  ax.plot([PL[-1, 0], PR[-1, 0]], [PL[-1, 1], PR[-1, 1]], '-', color='#c0392b', lw=0.8, zorder=4)
  ax.set_aspect('equal'); ax.set_xlim(-90, 90); ax.set_ylim(-90, 90)
  ax.set_xticks([-50, 0, 50]); ax.set_yticks([-50, 0, 50])
  ax.set_title(title, fontsize=8)
  ax.set_xlabel('$x$ (mm)', labelpad=1)
  ax.text(0.03, 0.03, f'iterations {int(first[0]["it"])}--{int(first[-1]["it"])}'.replace('--', '\u2013'), transform=ax.transAxes, fontsize=6.5)
axs[0][0].set_ylabel('$y$ (mm)', labelpad=1)
fig.tight_layout(pad=0.3, w_pad=0.4); fig.savefig(out); fig.savefig(out.replace('.pdf', '.png'), dpi=200); print('wrote', out)
