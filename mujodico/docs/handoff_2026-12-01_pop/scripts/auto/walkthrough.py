"""Single-seed walkthrough of the automated pipeline with one plot per stage (results/auto/walk/<task>_<seed>/).

  1_scene.png      object surface patches coloured by LP region (grey = blocked by the table), region normals, slots
  2_prior.png      LP prior per slot: activity over time x (regions + free), solved with lp_ipm (GPU block IPM)
  3_candidates.png the sampled whole grasps: mode-fixed slack, IK error, refinement violation broken down by constraint
  4_plan.png       best candidate: slot core positions relative to the object (IK vs refined), refined contact forces
  5_rollout.png    honest-law rollout vs plan: object height / xy, slot-object distances, wrist tracking
  python walkthrough.py GripperCubeLift:40
"""
import os, sys, json, time
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import numpy as np
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
import mujoco
import plan as PL, lp as L, refine as RF
import xfer_tool  # noqa: F401
import tgate_patch, truestep_patch; tgate_patch.enable(0.5e-3, 'true'); truestep_patch.enable()
from simtools import sim_true, metric
from scene import Scene, load_task
from kin import Kin, clear_of_env, slot_core

nm, _, sd = sys.argv[1].partition(':'); seed = int(sd or 0)
OUT = os.path.join(PL.RES_DIR, 'walk', f'{nm}_{seed}'); os.makedirs(OUT, exist_ok=True)
log = {}
S = Scene(load_task(nm, seed)); K_ = Kin(S, 3000); B = L.build(S, K_, Kreg=12); m = S.m; o = S.objects[0]
slots = B['slots']; sname = [m.geom(g).name or str(g) for g in slots]; Pn = len(B['R'])
print('slots', sname, 'regions', Pn, 'exclusions', len(B['excl']), 'k_lift', B['k_lift'], flush=True)

# ---- 1 scene
P = o['patches']; free = clear_of_env(S); lab = np.full(len(P['p']), -1)
for j, r in enumerate(B['R']): lab[r['members']] = j
fig = plt.figure(figsize=(7, 6)); ax = fig.add_subplot(111, projection='3d')
ax.scatter(*P['p'][lab < 0].T, c='lightgrey', s=6, label='blocked by table')
sc = ax.scatter(*P['p'][lab >= 0].T, c=lab[lab >= 0], cmap='tab20', s=10)
for j, r in enumerate(B['R']):
    ax.quiver(*r['c_body'], *(0.015 * r['n']), color='k', lw=1); ax.text(*(r['c_body'] + 0.018 * r['n']), str(j), fontsize=8)
ax.set_title(f'{nm} s{seed}: {len(P["p"])} patches, {Pn} regions, slots: {", ".join(sname)}', fontsize=9); ax.legend(fontsize=8)
fig.savefig(os.path.join(OUT, '1_scene.png'), dpi=110); plt.close(fig)

# ---- 2 prior (GPU block IPM)
import lp_ipm
t = time.perf_counter(); r = lp_ipm.solve_decomposed_ipm(B); log['lp_s'] = round(time.perf_counter() - t, 2)
prior = r['a']; log['lp_slack'] = float(np.sum(r['slack'])); print('LP', r['status'], log['lp_s'], 's, slack', log['lp_slack'], flush=True)
fig, axs = plt.subplots(1, len(slots), figsize=(3.2 * len(slots), 3.6), sharey=True)
for i, ax in enumerate(np.atleast_1d(axs)):
    A = np.c_[prior[:, i], np.clip(1 - prior[:, i].sum(1), 0, 1)]
    im = ax.imshow(A.T, aspect='auto', origin='lower', vmin=0, vmax=1, cmap='viridis')
    ax.set_title(sname[i], fontsize=9); ax.set_xlabel('step'); ax.axvline(B['k_lift'] - 0.5, color='w', lw=0.8)
    ax.set_yticks(range(Pn + 1)); ax.set_yticklabels([f'R{j}' for j in range(Pn)] + ['free'], fontsize=7)
fig.colorbar(im, ax=axs, shrink=0.8, label='activity'); fig.suptitle('LP prior (white line: LP lift step)', fontsize=10)
fig.savefig(os.path.join(OUT, '2_prior.png'), dpi=110); plt.close(fig)

# ---- 3 candidates
C = PL.sample_grasps(B, prior, np.random.default_rng(seed), 32); IKs = PL.IK(S, K_); rows = []
for c in C:
    Bc = PL.for_sequence(B, c); rmf, sl = PL.mode_fixed(Bc, c)
    X, errs, cps, path = PL.ik_plan(S, K_, Bc, c, IKs, r_mf=rmf)
    row = dict(grasp=[int(c[-1, i]) for i in range(len(slots))], slack=sl, k_lift=Bc['k_lift'], ik=float(errs.max()))
    if errs.max() <= PL.IK_TOL:
        Xr, cr, fw, viol = RF.refine_plan(IKs, S, Bc, c, X, path, B['mu'] * (1 + L.MARGIN), Bc['k_lift'])
        row.update(viol=viol, parts=dict(RF.refine_plan.parts))
    rows.append((row, c, Bc, rmf))
    print(json.dumps(row), flush=True)
fig, ax = plt.subplots(figsize=(11, 4)); keys = ['contact', 'balance', 'side', 'friction', 'clear']; x = np.arange(len(rows)); w = 0.16
for q, kk in enumerate(keys):
    ax.bar(x + (q - 2) * w, [rw.get('parts', {}).get(kk, np.nan) for rw, *_ in rows], w, label=kk)
ax.axhline(PL.REF_TOL, color='k', ls='--', lw=0.8, label='accept threshold'); ax.set_yscale('symlog', linthresh=1e-3)
ax.set_xticks(x); ax.set_xticklabels(['R' + ','.join('f' if j == Pn else str(j) for j in rw['grasp']) + ('\nIK x' if rw['ik'] > PL.IK_TOL else '') for rw, *_ in rows], fontsize=6, rotation=90)
ax.set_ylabel('refinement violation (scaled)'); ax.legend(fontsize=7, ncol=6); ax.set_title('sampled whole grasps (regions per slot; f = free); IK x = rejected by IK', fontsize=9)
fig.tight_layout(); fig.savefig(os.path.join(OUT, '3_candidates.png'), dpi=110); plt.close(fig)
log['n_cand'] = len(rows); log['n_ik_ok'] = sum(1 for rw, *_ in rows if rw['ik'] <= PL.IK_TOL)
log['n_refine_ok'] = sum(1 for rw, *_ in rows if rw.get('viol', 9) <= PL.REF_TOL)

# ---- 4 plan of the best candidate (lowest refinement violation)
ok = [z for z in rows if 'viol' in z[0]]
best = min(ok, key=lambda z: z[0]['viol']) if ok else min(rows, key=lambda z: z[0]['ik'])
row, c, Bc, rmf = best; X, errs, cps, path = PL.ik_plan(S, K_, Bc, c, IKs, r_mf=rmf)
Xr, cr, fw, viol = RF.refine_plan(IKs, S, Bc, c, X, path, B['mu'] * (1 + L.MARGIN), Bc['k_lift'])
log['best'] = row; N = c.shape[0]
def cores(XX):
    out = np.zeros((N + 1, len(slots), 3))
    for k in range(N + 1):
        IKs.set(XX[k], path[k]); R = path[k][1]
        for i, g in enumerate(slots): out[k, i] = R.T @ (slot_core(m, IKs.d, g)[0].mean(0) - path[k][0])
    return out
ci, cr_ = cores(X), cores(Xr)
fig, axs = plt.subplots(1, 3, figsize=(13, 3.8))
for i in range(len(slots)):
    for q, ax in enumerate(axs[:2]):
        ax.plot(ci[:, i, q], '--', color=f'C{i}'); ax.plot(cr_[:, i, q], '-', color=f'C{i}', label=sname[i])
axs[0].set_title('slot core x (object frame; dashed IK, solid refined)', fontsize=8); axs[1].set_title('slot core y', fontsize=8); axs[0].legend(fontsize=7)
for i in range(len(slots)):
    axs[2].plot([np.linalg.norm(fw[(k, i)]) if (k, i) in fw else np.nan for k in range(N)], 'o-', color=f'C{i}', ms=3, label=sname[i])
axs[2].axhline(9.81 * o['mass'], color='k', ls=':', lw=0.8, label='weight'); axs[2].set_title(f'refined contact force |f| (N); violation {viol:.3g}', fontsize=8); axs[2].legend(fontsize=7)
for ax in axs: ax.axvline(Bc['k_lift'] + 1, color='grey', lw=0.6); ax.set_xlabel('knot')
fig.tight_layout(); fig.savefig(os.path.join(OUT, '4_plan.png'), dpi=110); plt.close(fig)

# ---- 5 rollout (refined plan with its forces)
cps2 = {**cps, **cr}
us, Xs, info = PL.rollout_plan(S, Bc, IKs, Xr, c, rmf, cps2, path, sim_true, metric, forces=fw)
fin = float(metric(S.task, Xs[-1])); log['final'] = fin; log['lift_delay'] = info['lift_delay']
dt = m.opt.timestep; T = np.arange(len(Xs)) * dt; oa = o['qadr']; d = mujoco.MjData(m); ft = np.zeros(6)
dist = np.zeros((len(Xs), len(slots)))
for k in range(len(Xs)):
    d.qpos[:] = Xs[k, :m.nq]; mujoco.mj_kinematics(m, d)
    for i, g in enumerate(slots): dist[k, i] = min(mujoco.mj_geomDistance(m, d, g, e, 0.1, ft) for e in o['geoms'])
tk = Bc['tk'] if 'tk' in Bc else np.arange(N + 1) * T[-1] / N
fig, axs = plt.subplots(1, 3, figsize=(13, 3.8))
axs[0].plot(T, Xs[:, oa + 2], label='sim'); axs[0].plot(tk, [p[0][2] for p in path], 'k--', label='plan'); axs[0].set_title(f'object z (final metric {fin:.3g})', fontsize=8); axs[0].legend(fontsize=7)
axs[1].plot(T, Xs[:, oa] - Xs[0, oa], label='x'); axs[1].plot(T, Xs[:, oa + 1] - Xs[0, oa + 1], label='y'); axs[1].set_title('object xy drift (m)', fontsize=8); axs[1].legend(fontsize=7)
for i in range(len(slots)): axs[2].plot(T, 1e3 * dist[:, i], color=f'C{i}', label=sname[i])
axs[2].set_ylim(-5, 60); axs[2].axhline(0, color='k', lw=0.5); axs[2].set_title('slot-object distance (mm)', fontsize=8); axs[2].legend(fontsize=7)
for ax in axs: ax.set_xlabel('t (s)')
fig.tight_layout(); fig.savefig(os.path.join(OUT, '5_rollout.png'), dpi=110); plt.close(fig)
json.dump(log, open(os.path.join(OUT, 'summary.json'), 'w'), indent=1, default=float)
print('SUMMARY', json.dumps(log, default=float), flush=True)
