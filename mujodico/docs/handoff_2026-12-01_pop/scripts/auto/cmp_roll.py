"""side-by-side rollouts (honest law) of two control sequences on the same task/seed: object pose, wrist, jaws, pad gaps.
  python cmp_roll.py GripperCubeLift:40 out.png LABEL1=path1.npz LABEL2=path2.npz"""
import os, sys
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path[:0] = [HERE, os.path.join(os.path.dirname(HERE), 'geo')]
import numpy as np, mujoco
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
import xfer_tool  # noqa
import tgate_patch, truestep_patch; tgate_patch.enable(0.5e-3, 'true'); truestep_patch.enable()
from simtools import sim_true, metric
from scene import Scene, load_task, sdf_world
from kin import slot_core
nm, _, sd = sys.argv[1].partition(':'); seed = int(sd); out = sys.argv[2]
S = Scene(load_task(nm, seed)); m = S.m; o = S.objects[0]; oa = o['qadr']; d = mujoco.MjData(m)
jn = [m.joint(j).name for j in range(m.njnt)]; qa = {n: m.jnt_qposadr[j] for j, n in enumerate(jn)}
runs = [a.split('=', 1) for a in sys.argv[3:]]
fig, axs = plt.subplots(6, 1, figsize=(9, 15), sharex=True); dt = m.opt.timestep
for lab, f in runs:
    us = np.load(f)['us']; Xs = np.asarray(sim_true(S.task, us)); T = np.arange(len(Xs)) * dt
    fin = float(metric(S.task, Xs[-1]))
    gaps = np.zeros((len(Xs), len(o['slots'])))
    for k in range(len(Xs)):
        d.qpos[:] = Xs[k, :m.nq]; mujoco.mj_kinematics(m, d)
        for i, g in enumerate(o['slots']):
            c, r = slot_core(m, d, g, 1); gaps[k, i] = min(sdf_world(m, d, e, c[0]) for e in o['geoms']) - r
    z = Xs[:, oa + 2]; tilt = np.degrees(2 * np.arccos(np.clip(np.abs(np.sum(Xs[:, oa + 3:oa + 7] * Xs[0, oa + 3:oa + 7], 1)), 0, 1)))
    l, = axs[0].plot(T, z, label=f'{lab} (final {fin:.3g})'); c = l.get_color()
    axs[1].plot(T, 1e3 * np.linalg.norm(Xs[:, oa:oa + 2] - Xs[0, oa:oa + 2], axis=1), c=c, label=lab); axs[1].plot(T, tilt, c=c, ls=':')
    for w, ls in zip(['wx', 'wy', 'wz'], ['-', '--', ':']): axs[2].plot(T, Xs[:, qa[w]], c=c, ls=ls)
    for w, ls in zip(['wrx', 'wry', 'wrz'], ['-', '--', ':']): axs[3].plot(T, Xs[:, qa[w]], c=c, ls=ls)
    for w, ls in zip(['jl', 'jr'], ['-', '--']): axs[4].plot(T, Xs[:, qa[w]], c=c, ls=ls)
    for i, ls in enumerate(['-', '--', '-.', ':']): axs[5].plot(T, 1e3 * gaps[:, i], c=c, ls=ls)
    # print a compact trace
    print(lab, 'final', round(fin, 4), 'z at t=', {round(t, 2): round(float(z[int(t / dt) - 1]), 4) for t in (0.5, 1.0, 1.5, 2.0, len(Xs) * dt)},
          'first contact t per slot', [round(float(T[np.argmax(gaps[:, i] < 1e-3)]), 2) if (gaps[:, i] < 1e-3).any() else None for i in range(gaps.shape[1])],
          'max xy drift mm', round(float(1e3 * np.linalg.norm(Xs[:, oa:oa + 2] - Xs[0, oa:oa + 2], axis=1).max()), 1), 'max tilt deg', round(float(tilt.max()), 1),
          'jaws end', np.round(Xs[-1, [qa['jl'], qa['jr']]], 4).tolist(), 'wrist yaw end', round(float(Xs[-1, qa['wrz']]), 3))
for ax, t in zip(axs, ['object z (m)', 'object xy drift (mm, solid) / tilt (deg, dotted)', 'wrist x / y / z', 'wrist rx / ry / rz', 'jaw qpos jl (solid) jr (dashed)', 'pad-object gap mm (pad0, pad1, padr0, padr1)']):
    ax.set_title(t, fontsize=9)
axs[0].legend(fontsize=8); axs[1].legend(fontsize=8); axs[5].set_ylim(-5, 40); axs[-1].set_xlabel('t (s)')
fig.tight_layout(); fig.savefig(out, dpi=100)
