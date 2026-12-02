"""Paper plots: model perturbations (smoothed law, normal blend, effort floor, discovery schedules) and result charts.
All numbers in the result charts are copied from stored result rows (see the tables in the paper / handoff NOTES)."""
import os, sys
HERE = os.path.dirname(os.path.abspath(__file__)); OUT = os.path.join(HERE, '..', 'figs')
import numpy as np
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
plt.rcParams.update({'font.size': 8, 'font.family': 'serif', 'axes.linewidth': 0.6, 'axes.spines.top': False,
                     'axes.spines.right': False, 'xtick.major.width': 0.6, 'ytick.major.width': 0.6,
                     'legend.frameon': False, 'pdf.fonttype': 42})
BASE = '#9c9c9c'; OURS = '#257de0'; ALT = '#f47230'; AQUA = '#00b894'; INK = '#333333'


def save(fig, name):
  fig.savefig(os.path.join(OUT, name + '.pdf')); fig.savefig(os.path.join(OUT, name + '.png'), dpi=200); plt.close(fig)
  print('wrote', name)


# ------------------------------------------------------------------ (1) smoothed contact law
def fig_law():
  sys.path.insert(0, '/storage/ice1/5/3/gchou3/mujodico-dev/mujodico_transfer_2026-11-24/mujodico-main-dev')
  os.environ.setdefault('JAX_PLATFORMS', 'cpu')
  import jax; jax.config.update('jax_enable_x64', True)
  import jax.numpy as jp
  from mujodico.mjx._src import solver_sap_util as S
  dt, k, epsref = 0.05, 110.8033241 * 1e2, 0.002      # gripper task: timestep, contact stiffness (efc_k x stiffness scale), nominal smoothing
  phi = np.linspace(-0.004, 0.05, 2000)
  fig, ax = plt.subplots(figsize=(2.3, 1.75))
  cols = ['#0e3d7e', '#1b64be', '#338ced', '#84b9f3']
  for sig, c in zip([1.0, 0.1, 0.01, 0.001], cols):
    imp = S.hunt_crossley_normal_impulse(vn=jp.zeros_like(phi), phi0=jp.asarray(phi), dt=dt, k=k, d=1.0,
                                         contact_smoothing=sig * epsref, bounce_speed_tol=1e-3,
                                         far_field_margin=0.01, lookahead_ref=epsref)
    ax.semilogy(1e3 * phi, np.asarray(imp) / dt, color=c, lw=1.4, label=fr'$\sigma={sig:g}$')
  ax.semilogy(1e3 * phi, np.where(phi < 0, k * np.maximum(-phi, 1e-12), np.nan), color=INK, lw=1.2, ls='--', label=r'$\sigma=0$ (true)')
  ax.set_xlabel(r'gap $\phi$ (mm)'); ax.set_ylabel('normal force (N)')
  ax.set_ylim(1e-4, 1e2); ax.set_xlim(-4, 50); ax.axvline(0, color='0.8', lw=0.6, zorder=0)
  ax.legend(fontsize=6.5, loc='upper right', handlelength=1.4)
  fig.tight_layout(pad=0.3); save(fig, 'pert_law')


# ------------------------------------------------------------------ (2) normal blending (top view of a box, W = 1)
def unit(v): return v / np.linalg.norm(v, axis=-1, keepdims=True)


def box_normal(p, h):
  """outward normal of the box [-h, h]^2 at the nearest point to p (p outside)."""
  q = np.clip(p, -h, h); n = p - q
  inside = np.linalg.norm(n, axis=-1) < 1e-9
  n[inside] = 0
  return unit(n + 1e-12)


def fig_normals():
  h = 25.0
  fig, axs = plt.subplots(1, 2, figsize=(3.4, 1.95))
  ang = np.linspace(-np.pi, np.pi, 33)[:-1]
  for ax, (title, W) in zip(axs, [('true normals ($W=0$)', 0.0), ('blended normals ($W=1$)', 1.0)]):
    ax.add_patch(plt.Rectangle((-h, -h), 2 * h, 2 * h, fc='#f2c6bf', ec='k', lw=0.8))
    for rr in (34.0, 52.0):
      P = np.stack([rr * np.cos(ang), rr * np.sin(ang)], -1) * np.maximum(1, 1.0)
      P = P / np.max(np.abs(P), -1, keepdims=True) * rr        # points on a square ring around the box
      nt = box_normal(P, h); nr = unit(P)                      # cube: core = centre point -> ball normal
      nw = unit((1 - W) * nt + W * nr)
      ax.quiver(P[:, 0], P[:, 1], -nw[:, 0], -nw[:, 1], color=OURS if W else INK, scale=14, width=0.012, headwidth=3.5)
    # two pads on the near face: the direction in which each pad's barrier pull moves it
    for y0, c in ((-12.0, ALT), (12.0, ALT)):
      p = np.array([[-34.0, y0]]); nt = box_normal(p, h); nr = unit(p); nw = unit((1 - W) * nt + W * nr)[0]
      t = np.array([-nw[1], nw[0]]) * np.sign(y0) * (-1)
      ax.add_patch(plt.Circle(p[0], 4.5, fc=c, ec='k', lw=0.5, zorder=4))
    ax.set_aspect('equal'); ax.set_xlim(-60, 60); ax.set_ylim(-60, 60); ax.set_xticks([]); ax.set_yticks([])
    for s in ax.spines.values(): s.set_visible(False)
    ax.set_title(title, fontsize=7.5)
  fig.tight_layout(pad=0.6); save(fig, 'pert_normals')


# ------------------------------------------------------------------ (3) acquisition ratios and the effort band
def fig_acq():
  sys.path.insert(0, HERE); import render_lib as RL
  mu = 1e-3
  rows = []
  for task, seed in (('GripperCubeLift', 0), ('AllegroBarLift', 0)):
    t = RL.T.TASKS[task](seed); m = t.model
    R = np.diag(np.asarray(t.R)); lo, hi = (np.asarray(b) for b in t.u_bounds)
    a = mu / (R * (hi - lo) ** 2)
    names = [m.actuator(i).name for i in range(m.nu)]
    rows.append((task, names, a))
    print(task, [(n, round(float(x), 4)) for n, x in zip(names, a)])
  np.save(os.path.join(OUT, 'acq.npy'), np.array(rows, dtype=object), allow_pickle=True)
  fig, axs = plt.subplots(1, 2, figsize=(3.45, 1.85), gridspec_kw=dict(width_ratios=[10, 22]))
  lab_g = ['x', 'y', 'z', 'rx', 'ry', 'rz', 'L', 'R']
  for ax, (task, names, a), title in zip(axs, rows, ['gripper', 'Allegro on a wrist']):
    idx = np.arange(len(a))
    if task.startswith('Gripper'):
      cols = [ALT if i >= 6 else BASE for i in idx]; ticks = lab_g
    else:
      thumb = [i for i, n in enumerate(names) if 'th' in n.lower()]
      cols = [AQUA if i in thumb else BASE for i in idx]
      ticks = ['x', 'y', 'z', 'rx', 'ry', 'rz'] + ['ff'] + [''] * 3 + ['mf'] + [''] * 3 + ['rf'] + [''] * 3 + ['th'] + [''] * 3
    ax.bar(idx, a, color=cols, width=0.75)
    ax.set_yscale('log'); ax.set_ylim(1e-3, 30)
    ax.axhline(0.1, color=ALT, lw=0.8, ls='--'); ax.axhline(0.3, color=AQUA, lw=0.8, ls=':')
    ax.set_xticks(idx); ax.tick_params(axis='x', length=0); ax.set_xticklabels(ticks, fontsize=5.5, rotation=0)
    ax.set_title(title, fontsize=7.5)
  axs[0].set_ylabel(r'acquisition ratio $a_j$')
  axs[1].text(len(rows[1][2]) - 0.5, 0.115, r'$a_{\max}=0.1$', ha='right', va='bottom', fontsize=6, color=ALT)
  axs[1].text(len(rows[1][2]) - 0.5, 0.36, r'$a_{\min}=0.3$', ha='right', va='bottom', fontsize=6, color=AQUA)
  fig.tight_layout(pad=0.3, w_pad=0.6); save(fig, 'pert_acq')


# ------------------------------------------------------------------ (4) discovery-stage schedules (object mass scale vs IP iteration)
def fig_schedule():
  fig, ax = plt.subplots(figsize=(2.4, 1.7))
  ax.step([0, 320, 420], [0.3, 1, 1], where='post', color=OURS, lw=1.6, label='cube lift (light, then true)')
  ax.step([0, 160, 260, 420], [100, 10, 1, 1], where='post', color=AQUA, lw=1.6, label=r'Allegro bar (ramp $100\to10\to1$)')
  ax.step([0, 320, 420], [100, 1, 1], where='post', color=ALT, lw=1.2, ls='--', label='immovable, then true')
  ax.axhline(1, color='0.8', lw=0.6, zorder=0)
  ax.set_yscale('log'); ax.set_ylim(0.15, 3e4); ax.set_xlim(0, 420)
  ax.set_xlabel('first-exploration iteration'); ax.set_ylabel(r'mass scale $s_m$')
  ax.legend(fontsize=6, loc='upper right', handlelength=1.6)
  fig.tight_layout(pad=0.3); save(fig, 'pert_schedule')


# ------------------------------------------------------------------ (5) census: each discovery-model change vs the mechanism it targets
def fig_census():
  labs = ['blend only', '+ jaw band', r'+ inertia $\times10$', r'+ mass $\times0.3$', r'+ jaw band + mass $\times0.3$']
  strad = [24, 34, 35, 32, 40]; restor = [28, 24, 6, 30, 6]; secA = [3, 12, 8, 10, 13]
  fig, axs = plt.subplots(1, 3, figsize=(3.45, 1.6), sharey=True)
  y = np.arange(len(labs))[::-1]
  for ax, v, n, c, tt in zip(axs, (strad, secA, restor), (40, 13, 40), (OURS, ALT, BASE),
                             ('straddle', 'face-on', 'restoration')):
    ax.barh(y, v, 0.62, color=c); ax.set_xlim(0, n * 1.25); ax.set_title(f'{tt} /{n}', fontsize=6.3)
    for yi, vi in zip(y, v): ax.text(vi + n * 0.03, yi, str(vi), va='center', fontsize=5.8)
    ax.set_xticks([]); ax.spines['bottom'].set_visible(False)
  axs[0].set_yticks(y); axs[0].set_yticklabels(labs, fontsize=6)
  fig.tight_layout(pad=0.3, w_pad=0.3); save(fig, 'census')


# ------------------------------------------------------------------ (6) main results
def fig_results():
  fig, axs = plt.subplots(1, 3, figsize=(7.0, 1.9), gridspec_kw=dict(width_ratios=[4, 3, 5]))
  # (a) multi-stroke
  tasks = ['T-push hard\n(seeds 0-5)', 'T-push long\n(seeds 0-5)', 'Allegro pen\n(runs)']
  base = [2 / 6, 0 / 6, 0 / 1]; ours = [5 / 6, 5 / 6, 12 / 12]
  bl = ['2/6', '0/6', '0/1']; ol = ['5/6', '5/6', '12/12']
  x = np.arange(3)
  axs[0].bar(x - 0.2, base, 0.38, color=BASE, label='one-sided (PLF)'); axs[0].bar(x + 0.2, ours, 0.38, color=OURS, label='ours')
  for i in x:
    axs[0].text(i - 0.2, base[i] + 0.02, bl[i], ha='center', fontsize=5.8); axs[0].text(i + 0.2, ours[i] + 0.02, ol[i], ha='center', fontsize=5.8)
  axs[0].set_xticks(x); axs[0].set_xticklabels(tasks, fontsize=6.2); axs[0].set_title('(a) multi-stroke', fontsize=7.5)
  # (b) capsule
  labs = ['stall rule', 'response\nguard', '+ hand-off\n+ floor']; v = [11 / 40, 37 / 40, 40 / 40]; vl = ['11/40', '37/40', '40/40']
  axs[1].bar(np.arange(3), v, 0.6, color=[BASE, OURS, OURS])
  for i in range(3): axs[1].text(i, v[i] + 0.02, vl[i], ha='center', fontsize=5.8)
  axs[1].set_xticks(np.arange(3)); axs[1].set_xticklabels(labs, fontsize=6.2); axs[1].set_title('(b) capsule lift', fontsize=7.5)
  # (c) cube lift
  labs = ['S2', 'S2+jaw\nfloor', '+light\ncube', '+re-\nprojection']
  seen = [20, 25, 31, 33]; unseen = [11, None, 33, 34]
  x = np.arange(4)
  axs[2].bar(x - 0.2, np.array(seen) / 40, 0.38, color=[BASE, OURS, OURS, OURS], label='seeds 0-39')
  uu = [u if u is not None else 0 for u in unseen]
  axs[2].bar(x + 0.2, np.array(uu) / 40, 0.38, color=[BASE, OURS, OURS, OURS], alpha=0.55, hatch='////', ec='white', lw=0, label='unseen 40-79')
  for i in x:
    axs[2].text(i - 0.2, seen[i] / 40 + 0.02, f'{seen[i]}', ha='center', fontsize=5.8)
    if unseen[i] is not None: axs[2].text(i + 0.2, unseen[i] / 40 + 0.02, f'{unseen[i]}', ha='center', fontsize=5.8)
  axs[2].set_xticks(x); axs[2].set_xticklabels(labs, fontsize=6.2); axs[2].set_title('(c) cube lift, far start (/40)', fontsize=7.5)
  axs[2].legend(fontsize=5.8, loc='upper left', ncol=2)
  axs[0].legend(fontsize=5.8, loc='upper left', ncol=2)
  for ax in axs: ax.set_ylim(0, 1.32); ax.set_yticks([0, 0.5, 1])
  axs[0].set_ylabel('success rate')
  fig.tight_layout(pad=0.3, w_pad=0.8); save(fig, 'results_bars')


# ------------------------------------------------------------------ (7) fidelity-cycle trace and Allegro plateau
def fig_cycles():
  fig, ax = plt.subplots(figsize=(2.3, 1.7))
  r = [1.901, 1.407, 0.0654, 0.0175, 0.0045]   # V14 PushT2dHard seed 0 (handoff_2026-11-22/results/vcycle/final.jsonl cyc_log 'start', then final true_goal)
  ax.semilogy(np.arange(len(r)), r, '-o', color=OURS, ms=3.5, lw=1.4)
  ax.axhline(0.01, color=INK, lw=0.7, ls='--'); ax.text(0.1, 0.012, r'$\eta_{\mathrm{s}}$', fontsize=7)
  ax.set_xlabel('start of fidelity cycle $c$'); ax.set_ylabel(r'true goal $r(U^\star)$')
  ax.set_xticks(range(len(r))); ax.set_xticklabels([str(i) for i in range(1, len(r))] + ['end'])
  fig.tight_layout(pad=0.3); save(fig, 'cycles')


def fig_plateau():
  dl = [0, 5, 10, 20, 30, 40, 50, 70, 100, 150]
  J = [73.03, 73.09, 73.21, 73.36, 73.44, 73.35, 72.94, 72.5, 52.0, 27.2]
  fig, ax = plt.subplots(figsize=(2.3, 1.7))
  ax.plot(dl, J, '-o', color=AQUA, ms=3, lw=1.4)
  ax.axvspan(0, 50, color='0.92', zorder=0); ax.text(25, 40, 'servo\ndead zone', ha='center', fontsize=6.5, color='0.35')
  ax.set_xlabel('wrist-target raise (mm)'); ax.set_ylabel('plan cost $J$')
  fig.tight_layout(pad=0.3); save(fig, 'plateau')


if __name__ == '__main__':
  todo = sys.argv[1:] or ['law', 'normals', 'acq', 'schedule', 'census', 'results', 'cycles', 'plateau']
  for n in todo:
    globals()['fig_' + n]()
