"""Per-finger contact timeline for saved Allegro ball trajectories (true-law rollouts).
usage: ab_contacts.py <traj_dir> <label> <Task> [<Task> ...]"""
import sys, glob, json, numpy as np, mujoco
sys.path.insert(0, '/storage/ice1/5/3/gchou3/mujodico-dev/mujodico_transfer_2026-11-24/mujodico-main-dev/mujodico/docs/handoff_2026-11-14/followup/scripts')
import hard_tasks  # noqa
from mujodico.examples.benchmark_ippas import make_task
TOUCH = 0.002
def yaw(q): return 2 * np.arctan2(q[3], q[0])
def wrap(a): return (a + np.pi) % (2 * np.pi) - np.pi
d, lab, tasks = sys.argv[1], sys.argv[2], sys.argv[3:]
rows = []
for T in tasks:
    for f in sorted(glob.glob(f'{d}/{lab}_{T}_*.npz'), key=lambda p: int(p.split('_')[-1][:-4])):
        seed = int(f.split('_')[-1][:-4]); z = np.load(f); xs = z['xs']
        t = make_task(T, seed); m = t.model; dat = mujoco.MjData(m)
        ball = [g for g in range(m.ngeom) if m.body(m.geom_bodyid[g]).name == 'object' and m.geom_contype[g]]
        groups = {}
        for g in range(m.ngeom):
            bn = m.body(m.geom_bodyid[g]).name
            if not (m.geom_contype[g] or m.geom_conaffinity[g]) or bn == 'object': continue
            k = bn[:2] if bn[:2] in ('ff', 'mf', 'rf', 'th') else ('palm' if 'palm' in bn else None)
            if k: groups.setdefault(k, []).append(g)
        names = ['ff', 'mf', 'rf', 'th', 'palm']
        D = np.full((len(xs), len(names)), np.inf); ft = np.zeros(6)
        for i, x in enumerate(xs):
            dat.qpos[:] = x[:m.nq]; mujoco.mj_forward(m, dat)
            for j, n in enumerate(names):
                for g in groups.get(n, []):
                    D[i, j] = min(D[i, j], mujoco.mj_geomDistance(m, dat, ball[0], g, 0.05, ft))
        C = D < TOUCH
        ev = {n: dict(make=int(((~C[:-1, j]) & C[1:, j]).sum()), brk=int((C[:-1, j] & ~C[1:, j]).sum()))
              for j, n in enumerate(names)}
        def rel(q):   # rotation from the start orientation, as a quaternion
            r = np.zeros(4); qi = np.zeros(4); mujoco.mju_negQuat(qi, xs[0, 19:23]); mujoco.mju_mulQuat(r, q, qi); return r
        ang = np.unwrap([yaw(rel(x[19:23])) for x in xs]); goal = yaw(rel(t.x_goal[19:23]))
        aerr = np.rad2deg(2 * np.arccos(min(1.0, abs(float(np.dot(xs[-1, 19:23] / np.linalg.norm(xs[-1, 19:23]), t.x_goal[19:23]))))))
        nfing = C[:, :4].sum(1)
        rows.append(dict(task=T, seed=seed, goal_deg=round(float(np.rad2deg(goal)), 1), final_deg=round(float(np.rad2deg(ang[-1])), 1),
                         angle_err_deg=round(float(aerr), 1), pos_err_cm=round(float(100 * np.linalg.norm(xs[-1, 16:19] - t.x_goal[16:19])), 2),
                         max_ball_shift_cm=round(float(100 * np.linalg.norm(xs[:, 16:19] - t.x_0[16:19], axis=1).max()), 2),
                         breaks={n: ev[n]['brk'] for n in names}, makes={n: ev[n]['make'] for n in names},
                         finger_breaks=sum(ev[n]['brk'] for n in names[:4]),
                         min_fingers_touching=int(nfing.min()), frac_palm=round(float(C[:, 4].mean()), 2),
                         timeline=''.join('0123456789'[k] for k in nfing)))
        np.save(f'{d}/contact_{lab}_{T}_{seed}.npy', C)
for r in rows: print(json.dumps(r))
