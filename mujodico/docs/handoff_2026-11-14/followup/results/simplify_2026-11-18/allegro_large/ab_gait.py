"""Finger-gait check: per finger, azimuth (around the ball centre, world xy) of the finger's
closest point; for each interior non-contact gap (>= 2 steps) report how far the finger moved
around the ball, signed so that + = WITH the ball's rotation, - = back against it (a regrasp stroke).
usage: ab_gait.py <traj_dir> <label> <Task> ..."""
import sys, glob, json, numpy as np, mujoco
sys.path.insert(0, '/storage/ice1/5/3/gchou3/mujodico-dev/mujodico_transfer_2026-11-24/mujodico-main-dev/mujodico/docs/handoff_2026-11-14/followup/scripts')
import hard_tasks  # noqa
from mujodico.examples.benchmark_ippas import make_task
TOUCH = 0.002
d, lab, tasks = sys.argv[1], sys.argv[2], sys.argv[3:]
for T in tasks:
    for f in sorted(glob.glob(f'{d}/{lab}_{T}_*.npz'), key=lambda p: int(p.split('_')[-1][:-4])):
        seed = int(f.split('_')[-1][:-4]); xs = np.load(f)['xs']
        t = make_task(T, seed); m = t.model; dat = mujoco.MjData(m)
        ball = [g for g in range(m.ngeom) if m.body(m.geom_bodyid[g]).name == 'object' and m.geom_contype[g]][0]
        groups = {}
        for g in range(m.ngeom):
            bn = m.body(m.geom_bodyid[g]).name
            if (m.geom_contype[g] or m.geom_conaffinity[g]) and bn[:2] in ('ff', 'mf', 'rf', 'th'):
                groups.setdefault(bn[:2], []).append(g)
        names = ['ff', 'mf', 'rf', 'th']; N = len(xs)
        D = np.full((N, 4), np.inf); AZ = np.zeros((N, 4)); ft = np.zeros(6)
        for i, x in enumerate(xs):
            dat.qpos[:] = x[:m.nq]; mujoco.mj_forward(m, dat); c = dat.xpos[m.body('object').id]
            for j, n in enumerate(names):
                for g in groups[n]:
                    dd = mujoco.mj_geomDistance(m, dat, ball, g, 0.2, ft)
                    if dd < D[i, j]:
                        D[i, j] = dd; p = ft[3:6] - c; AZ[i, j] = np.arctan2(p[1], p[0])
        AZ = np.unwrap(AZ, axis=0); C = D < TOUCH
        qi = np.zeros(4); r = np.zeros(4); mujoco.mju_negQuat(qi, xs[0, 19:23]); mujoco.mju_mulQuat(r, t.x_goal[19:23], qi)
        sgn = np.sign(2 * np.arctan2(r[3], r[0]))
        strokes, gaps = [], 0
        for j in range(4):
            c = C[:, j]; on = np.flatnonzero(c)
            if len(on) == 0: continue
            k = on[0]
            while k < N:
                # end of current contact period
                e = k
                while e + 1 < N and c[e + 1]: e += 1
                nx = e + 1
                while nx < N and not c[nx]: nx += 1
                if nx >= N: break
                if nx - e - 1 >= 2:
                    gaps += 1
                    strokes.append(round(float(np.rad2deg(sgn * (AZ[nx, j] - AZ[e, j]))), 0))
                k = nx
        back = [s for s in strokes if s < -10]
        # carried: azimuth travel with the ball while in contact
        carried = [float(np.rad2deg(sgn * (AZ[i + 1, j] - AZ[i, j]))) for j in range(4) for i in range(N - 1) if C[i, j] and C[i + 1, j]]
        print(json.dumps(dict(task=T, seed=seed, gaps=gaps, back_strokes=len(back), back_deg=sorted(back), other=[s for s in strokes if s >= -10],
                              carried_deg_total=round(sum(carried), 0))))
