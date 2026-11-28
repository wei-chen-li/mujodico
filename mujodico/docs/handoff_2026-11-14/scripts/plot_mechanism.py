import numpy as np, matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Circle
S = '<RESULTS_DIR>'
base = np.load(f'{S}/diag_seed0.npz'); tail = np.load(f'{S}/abl_tail_seed0.npz'); jg = np.load(f'{S}/abl_jgrad_seed0.npz')
SURF, INK, INK2, GRID = '#fcfcfb', '#0b0b0b', '#52514e', '#e4e3df'
BLUE, ORANGE, AQUA = '#2a78d6', '#eb6834', '#1baf7a'
ramp = ['#cde2fb', '#9ec5f4', '#6da7ec', '#3987e5', '#256abf', '#184f95', '#0d366b']
plt.rcParams.update({'font.size': 9, 'axes.edgecolor': INK2, 'axes.labelcolor': INK, 'xtick.color': INK2,
                     'ytick.color': INK2, 'text.color': INK, 'axes.titlecolor': INK, 'figure.facecolor': SURF,
                     'axes.facecolor': SURF, 'axes.grid': True, 'grid.color': GRID, 'grid.linewidth': 0.6,
                     'axes.spines.top': False, 'axes.spines.right': False, 'legend.frameon': False})
fig = plt.figure(figsize=(12, 5.2), dpi=150)
gs = fig.add_gridspec(3, 2, width_ratios=[1.25, 1], hspace=0.55, wspace=0.28)
ax = fig.add_subplot(gs[:, 0])
x0 = base['x0']; po0 = x0[2:4]
ks = [1, 6, 12, 15, 25, 30, 50]
ax.add_patch(Circle(po0, 0.08, color='#d9d8d3', zorder=1)); ax.add_patch(Circle(po0, 0.13, fill=False, ls='--', lw=1, ec=INK2, zorder=1))
ax.plot([0], [0], marker='x', ms=9, mew=2, color=INK, ls='none', zorder=3)
ax.annotate('goal', (0, 0), (6, -12), textcoords='offset points', color=INK2)
ax.annotate('object (start)', po0, (-10, 68), textcoords='offset points', color=INK2, ha='center')
ax.annotate('touching radius', po0 + [-0.13, 0.03], (-4, 4), textcoords='offset points', color=INK2, fontsize=8, ha='right')
pts = []
for i, k in enumerate(ks):
    xs, cf = base[f'xs_{k}'], base[f'cfs_{k}'][:, 0]
    t = int(np.argmax(cf)); p = xs[t, 0:2]; pts.append(p)
    ax.plot(*p, marker='o', ms=7.5, color=ramp[i], mec=SURF, mew=1, ls='none', zorder=4)
    ax.annotate(f'k={k}', p, (6, 5) if k != 1 else (-22, 10), textcoords='offset points', fontsize=8, color=INK)
pts = np.array(pts); ax.plot(pts[:, 0], pts[:, 1], color=BLUE, lw=1.4, alpha=0.6, zorder=3)
ax.plot(*x0[0:2], marker='s', ms=7, color=INK, ls='none', zorder=4); ax.annotate('pusher start', x0[0:2], (6, -12), textcoords='offset points', color=INK2)
xt = tail['xs_200']; xj = jg['xs_200']
ax.plot(*xt[int(np.argmax(tail['cfs_200'][:, 0])), 0:2], marker='D', ms=7, color=ORANGE, ls='none', zorder=5)
tj = int(np.argmax(jg['cfs_200'][:, 0])); ax.plot(*xj[tj, 0:2], marker='^', ms=8, color=AQUA, ls='none', zorder=5)
ax.annotate('no far-field tail: never moves', x0[0:2], (6, 8), textcoords='offset points', color=ORANGE, fontsize=8)
ax.annotate('no dJ/dq gradient:\nstuck on near side', xj[tj, 0:2], (-6, -26), textcoords='offset points', color=AQUA, fontsize=8, ha='right')
ax.set_aspect('equal'); ax.set_xlim(-0.25, 0.95); ax.set_ylim(-0.3, 0.5)
ax.set_xlabel('x [m]'); ax.set_ylabel('y [m]')
ax.set_title('Pusher position at the stage of largest lifted force,\nper IP-PAS iterate k (circle pushing, seed 0)', fontsize=9.5, loc='left')
rows = {'baseline': base['rows'], 'no far-field tail': tail['rows'], 'no dJ/dq gradient': jg['rows']}
cols = {'baseline': BLUE, 'no far-field tail': ORANGE, 'no dJ/dq gradient': AQUA}
a1 = fig.add_subplot(gs[0, 1]); a2 = fig.add_subplot(gs[1, 1]); a3 = fig.add_subplot(gs[2, 1])
for n, r in rows.items():
    a1.plot(r[:, 0], r[:, 2], color=cols[n], lw=2, label=n); a2.plot(r[:, 0], r[:, 6], color=cols[n], lw=2, label=n)
a1.set_ylabel('goal error'); a1.set_yscale('log'); a1.legend(fontsize=7.5, loc='lower left', ncol=1)
a2.set_ylabel('push-direction alignment\n(force-weighted cos)'); a2.set_ylim(-1.1, 1.1)
r = rows['baseline']
a3.plot(r[:, 0], r[:, 7], color=BLUE, lw=2, label='max lifted force')
a3.plot(r[:, 0], r[:, 9], color=ORANGE, lw=2, label='max physical force f_contact(x,u)')
a3.set_ylabel('impulse [N·s]'); a3.set_yscale('symlog', linthresh=0.01); a3.legend(fontsize=7.5, loc='upper left')
for a in (a1, a2, a3):
    a.set_xscale('log'); a.set_xlim(1, 200); a.tick_params(labelsize=8)
    for kk, lab in [(12, 'A→B'), (30, 'B→C')]:
        a.axvline(kk, color=GRID, lw=1.2)
a3.set_xlabel('IP-PAS iteration k')
a1.set_title('A: radial approach | B: migrate with fictitious force | C: contact, restore', fontsize=8, loc='right', color=INK2)
fig.savefig(f'{S}/lms_mechanism_seed0.png', bbox_inches='tight', facecolor=SURF)
print('ok')
