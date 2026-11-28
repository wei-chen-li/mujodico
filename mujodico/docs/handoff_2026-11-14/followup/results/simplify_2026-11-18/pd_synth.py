"""Palm-down fingertip grasp synthesis (static, gravity reversed): SLSQP over joint angles q,
ball centre c and fingertip forces f.  Writes the best feasible solution to pd_synth.npz."""
import sys, numpy as np, mujoco
from scipy.optimize import minimize
sys.path.insert(0, '/storage/ice1/5/3/gchou3/mujodico-dev/mujodico_transfer_2026-11-24/mujodico-main-dev/mujodico/docs/handoff_2026-11-14/followup/scripts'); import hard_tasks
from mujodico.examples.benchmark_ippas import make_task
SP = '/tmp/claude-1000/-home-gchou-PycharmProjects-mujodico-main-dev-mujodico/cb549af0-a1b1-4f17-9707-58c359c2cafc/scratchpad'
import os as _os
_MASS=float(_os.environ.get('MASS','0.526')); _KP=float(_os.environ.get('KP','1'))
def _apply(m):
    b=m.body('object').id; s=_MASS/m.body_mass[b]; m.body_mass[b]*=s; m.body_inertia[b]*=s
    m.actuator_gainprm[:16,0]=_KP; m.actuator_biasprm[:16,1]=-_KP
_TAG=f"m{_MASS:g}_kp{_KP:g}"
t = make_task('AllegroBallTableLarge', 0); m = t.model; _apply(m); d = mujoco.MjData(m)
m.opt.gravity[:] = [0, 0, 9.81]                     # palm-down equivalent
R, RT, KP = 0.05, 0.012, _KP
MU = float(_os.environ.get("MU", "0.5"))
FMIN = float(sys.argv[2]) if len(sys.argv) > 2 else 1.5
tips = [m.body(n).id for n in ('ff_tip', 'mf_tip', 'rf_tip', 'th_tip')]
_tipg = None
coll = lambda bn: [g for g in range(m.ngeom) if m.body(m.geom_bodyid[g]).name == bn and (m.geom_contype[g] or m.geom_conaffinity[g])][0]
palm_g, ball_g = coll('palm'), coll('object')
tip_geoms = [coll(n) for n in ('ff_tip', 'mf_tip', 'rf_tip', 'th_tip')]
link_boxes = hard_tasks.allegro_clearance_spec(m)['boxes']   # visual-only link boxes: keep out of the ball
CLR = float(_os.environ.get('CLR', '0.001'))
lo, hi = m.jnt_range[:16, 0].copy(), m.jnt_range[:16, 1].copy()
clo, chi = m.actuator_ctrlrange[:16, 0], m.actuator_ctrlrange[:16, 1]
mass = float(m.body_mass[m.body('object').id]); W = mass * np.array([0, 0, 9.81])
nT = len(tips)
def unpack(z): return z[:16], z[16:19], z[19:].reshape(nT, 3)
def kin(q, c):
    d.qpos[:] = t.x_0[:m.nq]; d.qpos[:16] = q; d.qpos[16:19] = c; d.qvel[:] = 0
    mujoco.mj_forward(m, d)
    S = np.array([d.geom_xpos[g] for g in tip_geoms]); out = []   # tip collision-sphere centres
    for i, b in enumerate(tips):
        s = S[i]; nvec = (c - s) / np.linalg.norm(c - s)    # tip -> ball centre (direction of push)
        p = c - R * nvec                                     # contact point on ball surface
        jp = np.zeros((3, m.nv)); mujoco.mj_jac(m, d, jp, None, p, b)
        out.append((s, p, nvec, jp[:, :16]))
    return out
def servo_u(q, c, f):
    K = kin(q, c); tau = d.qfrc_bias[:16].copy()            # gravity on the finger links
    for (s, p, n, J), fi in zip(K, f): tau += J.T @ fi       # ball pushes back on the finger with -f
    return q + tau / KP
def eqs(z):
    q, c, f = unpack(z); K = kin(q, c)
    e = [np.linalg.norm(s - c) - R - RT for (s, p, n, J) in K]
    e += list(f.sum(0) + W)
    e += list(sum(np.cross(p - c, fi) for (s, p, n, J), fi in zip(K, f)))
    return np.array(e)
def ineqs(z):
    q, c, f = unpack(z); K = kin(q, c); g = []
    for (s, p, n, J), fi in zip(K, f):
        fn = fi @ n; ft = fi - fn * n
        g += [fn - FMIN, MU * fn - np.linalg.norm(ft)]
    gd = np.zeros(6); g.append(mujoco.mj_geomDistance(m, d, palm_g, ball_g, 0.1, gd) - 0.001)
    g += [mujoco.mj_geomDistance(m, d, gb, ball_g, 0.1, gd) - CLR for gb in link_boxes]
    u = servo_u(q, c, f); g += list(u - clo - 0.05) + list(chi - u - 0.05)
    return np.array(g)
def obj(z):
    q, c, f = unpack(z); u = servo_u(q, c, f)
    return 0.05 * np.sum(f ** 2) + np.sum((u - q) ** 2)
rng = np.random.default_rng(int(sys.argv[1]) if len(sys.argv) > 1 else 0)
best = None
bounds = [(a + 0.02, b - 0.02) for a, b in zip(lo, hi)] + [(-0.12, 0.08), (-0.08, 0.08), (0.03, 0.14)] + [(-20, 20)] * (3 * nT)
for trial in range(int(_os.environ.get('TRIALS', '8'))):
    q0 = np.clip(t.x_0[:16] + rng.normal(0, 0.35, 16), lo + 0.03, hi - 0.03)
    c0 = t.x_0[16:19] + rng.normal(0, 0.01, 3)
    f0 = np.tile(-W / nT, (nT, 1)).ravel()
    z0 = np.concatenate([q0, c0, f0])
    r = minimize(obj, z0, method='SLSQP', bounds=bounds,
                 constraints=[{'type': 'eq', 'fun': eqs}, {'type': 'ineq', 'fun': ineqs}],
                 options=dict(maxiter=400, ftol=1e-9))
    ce, ci = np.abs(eqs(r.x)).max(), -min(0, ineqs(r.x).min())
    ok = ce < 1e-5 and ci < 1e-5
    q, c, f = unpack(r.x)
    print(f'trial {trial}: success={r.success} feasible={ok} eq_viol {ce:.1e} ineq_viol {ci:.1e} obj {r.fun:.3f} '
          f'|f| {np.linalg.norm(f, axis=1).round(2)} ball {c.round(3)}', flush=True)
    if ok and (best is None or r.fun < best[0]): best = (r.fun, r.x.copy())
if best is not None:
    q, c, f = unpack(best[1]); u = servo_u(q, c, f)
    np.savez(f'{SP}/pd_synth_{_TAG}_mu{MU:g}_f{FMIN:g}_clr.npz', q=q, c=c, f=f, u=u)
    print('BEST obj %.3f  q deg %s\n u deg %s\n ball %s' % (best[0], np.rad2deg(q).round(0).tolist(), np.rad2deg(u).round(0).tolist(), c.round(4)))
else:
    print('NO FEASIBLE GRASP')
