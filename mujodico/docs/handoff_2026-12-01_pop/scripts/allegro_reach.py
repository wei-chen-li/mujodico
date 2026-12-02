"""Fingertip reach regions of the Allegro pinch in the pinch plane (wrist frame x-z, bar axis along wrist y), by IK on a
grid (handik.ik, the same IK the scripted pinch uses). Finger group = ff / mf / rf at y = +s, 0, -s (spread s = 0.04) and the
same (x, z); thumb at y = 0. Writes results/allegro_reach.npz (grid, reachable masks, tip-geom radius) and prints the largest
axis-aligned box inside each reachable set (used as the M4 reach constraint)."""
import os, sys
os.environ.setdefault('JAX_PLATFORMS', 'cpu')
H = 'mujodico/docs'
for dd in ('handoff_2026-11-23_bench/scripts', 'handoff_2026-11-24_pace/scripts', 'handoff_2026-11-22/scripts', 'handoff_2026-11-14/followup/scripts',
           'handoff_2026-11-25_mech/scripts', 'handoff_2026-11-27_diag/scripts', 'handoff_2026-11-28_fixes/scripts', 'handoff_2026-11-28_r3/scripts',
           'handoff_2026-11-29_local/scripts', 'handoff_2026-11-29_pace/scripts', 'handoff_2026-11-29_tools/scripts', 'handoff_2026-11-30_allegro/scripts'):
    sys.path.insert(0, os.path.join(H, dd))
import numpy as np, mujoco
import bench_tasks as T, mech_tasks, diag_tasks, fix_tasks, r3_tasks, loc_tasks, pace_tasks  # noqa
import tool_tasks, clean_tasks  # noqa
import handik as HK
t = T.TASKS['AllegroBBarLift20H'](0); m = t.model
wa = T._qpos_adr(m, 'wx')
q0 = np.zeros(m.nq)
for j in range(m.njnt):
    if m.jnt_type[j] == mujoco.mjtJoint.mjJNT_FREE: q0[m.jnt_qposadr[j] + 3] = 1.0
q0[wa:wa + 6] = 0.0; q0[T._qpos_adr(m, 'thj0')] = 1.4
g = {f: HK.tip_geom(m, f) for f in ('ff', 'mf', 'rf', 'th')}
print('tip geoms', {f: (mujoco.mjtGeom(m.geom_type[i]).name, m.geom_size[i].round(4).tolist()) for f, i in g.items()})
xs = np.arange(-0.08, 0.0801, 0.005); zs = np.arange(-0.17, -0.019, 0.005); s = 0.04
okF = np.zeros((len(xs), len(zs)), bool); okT = np.zeros_like(okF)
qF = q0.copy(); qT = q0.copy()
fj = sum([HK.FINGER_JOINTS[f] for f in ('ff', 'mf', 'rf')], []); tj = HK.FINGER_JOINTS['th']
for i, x in enumerate(xs):
    for k, z in enumerate(zs):
        qa, e = HK.ik(m, qF, {g['ff']: [x, s, z], g['mf']: [x, 0, z], g['rf']: [x, -s, z]}, fj, iters=400)
        okF[i, k] = e < 1e-3
        if okF[i, k]: qF = qa
        qb, e2 = HK.ik(m, qT, {g['th']: [x, 0, z]}, tj, iters=400)
        okT[i, k] = e2 < 1e-3
        if okT[i, k]: qT = qb
    print(f'x {x:+.3f}: fingers {okF[i].sum():2d} thumb {okT[i].sum():2d}', flush=True)


def box(ok):
    best = (0, None)
    for i0 in range(len(xs)):
        for i1 in range(i0, len(xs)):
            for k0 in range(len(zs)):
                for k1 in range(k0, len(zs)):
                    if ok[i0:i1 + 1, k0:k1 + 1].all():
                        a = (i1 - i0 + 1) * (k1 - k0 + 1)
                        if a > best[0]: best = (a, (xs[i0], xs[i1], zs[k0], zs[k1]))
    return best[1]
bF, bT = box(okF), box(okT)
print('finger-group box x [%.3f, %.3f] z [%.3f, %.3f]' % bF); print('thumb box x [%.3f, %.3f] z [%.3f, %.3f]' % bT)
np.savez('mujodico/docs/handoff_2026-12-01_pop/results/allegro_reach.npz', xs=xs, zs=zs, okF=okF, okT=okT, boxF=np.array(bF), boxT=np.array(bT),
         rtip=np.array([m.geom_size[g['ff']][0], m.geom_size[g['th']][0]]))
