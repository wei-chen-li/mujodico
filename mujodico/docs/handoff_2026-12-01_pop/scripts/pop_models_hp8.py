"""HP8 (2026-12-01): A-T / A-B abstract models for the OLD 2D push tasks PushT2d and PushBox2d (base law).

Same construction as pop_models_pusht.push_t_mj with use_cells=True (E1's A-T v2: contact faces + convex free cells,
quasi-static viscous object law from the joint damping, velocity-servo command bound), parameterized by geometry:

  push_t5_mj2   PushT2d   (extra_tasks.PushT2d: T geometry as PushT2dHard, yaw drawn from +-1.0, H = 100 -> 5 s),
                Q = 5 (x^2+y^2) + 0.5 yaw^2. Default N = 20 (dt 0.25, as E1's N = 28 for 7 s).
  push_box_mj2  PushBox2d (examples/tasks/push_box_2d.py: box half sizes 0.15 x 0.08, joint at the box centre, same
                damping 20 / 0.4, same velocity servo kv 10 +-0.5, pusher r 0.03 frictionless (condim 1), pusher start
                (-0.1, -0.15), box pose rng.uniform([0.1, 0.05, -1], [0.3, 0.25, 1]), H = 80 -> 4 s),
                Q = 5 (x^2+y^2) + 0.1 yaw^2, Qf = 80 Q, R = 0.01. Default N = 16 (dt 0.25).
                Faces: top, right, bottom, left (inflated by r, extents shrunk by eta); free cells: the 4 half-spaces
                outside each face (consecutive cells overlap in a corner quadrant).

Both carry o.meta['knot_sets'] (per mode: (A_eq, b_eq, A_ub, b_ub) on the pusher point in the object frame) and
o.meta['pad_points'] (x -> [pusher point]) so pop_round.py --sampler markov (generic transition-restricted sampler)
applies. register(pop_models) adds the names to pop_models.make in-process (pop_models.py itself is not edited).
"""
import os, sys
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
TAP = '/storage/ice1/5/3/gchou3/tap_sos_jax_paper'
for p_ in (TAP, HERE):
    if p_ not in sys.path: sys.path.insert(0, p_)
from tap_sos_jax.strom import StromOCP  # noqa: E402
import pop_models_pusht as PT  # noqa: E402

R_P = 0.03; B_LIN = 20.0; B_ROT = 0.4; KV = 10.0; DT_TASK = 0.05


def geom_T(eta=0.005):
    return dict(faces=PT.faces(R_P, eta), cells=PT.cells(R_P), face_cell=list(PT.FACE_CELL), ring=list(PT.RING),
                modes=['top', 'rend', 'urbar', 'sright', 'sbot', 'sleft', 'ulbar', 'lend'],
                cells_names=['f_top', 'f_right', 'f_pockR', 'f_bot', 'f_pockL', 'f_left'])


HX, HY = 0.15, 0.08


def geom_box(eta=0.005, hx=HX, hy=HY, r=R_P):
    faces = [(1, hy + r, -hx + eta, hx - eta, -1),      # top: Fy <= 0
             (0, hx + r, -hy + eta, hy - eta, -1),      # right: Fx <= 0
             (1, -(hy + r), -hx + eta, hx - eta, +1),   # bottom: Fy >= 0
             (0, -(hx + r), -hy + eta, hy - eta, +1)]   # left: Fx >= 0
    cells = [[(1, +1, hy + r)], [(0, +1, hx + r)], [(1, -1, -(hy + r))], [(0, -1, -(hx + r))]]
    ring = [(hx + r, hy + r), (hx + r, -(hy + r)), (-(hx + r), -(hy + r)), (-(hx + r), hy + r)]
    return dict(faces=faces, cells=cells, face_cell=[0, 1, 2, 3], ring=ring, modes=['top', 'right', 'bottom', 'left'],
                cells_names=['f_top', 'f_right', 'f_bot', 'f_left'])


def knot_sets(G):
    """per mode (faces, then cells): (A_eq, b_eq, A_ub, b_ub) on the 2D pusher point (object frame)."""
    K = []
    for ax, val, lo, hi, _ in G['faces']:
        t = 1 - ax; e = np.eye(2)
        K.append(([e[ax]], [val], [-e[t], e[t]], [-lo, hi]))
    for rows in G['cells']:
        Au = []; bu = []
        for ax, sg, v in rows:
            Au.append(-sg * np.eye(2)[ax]); bu.append(-sg * v)
        K.append(([], [], Au, bu))
    return K


def _sq(p): return p * p


def push_poly(G, N, th0, sx0, sy0, w_start, T, wq, F_max=4.0, cscale=0.1, fc_min=0.7, implied=True, name='push_poly',
              umax=0.45):
    dt = T / N; M = dt / DT_TASK; a = dt / B_LIN; b = dt / B_ROT
    FC = G['faces']; CL = G['cells']; FCELL = G['face_cell']; nf = len(FC); nm = nf + len(CL)
    c0, s0 = np.cos(th0), np.sin(th0)
    dx, dy = w_start[0] - sx0, w_start[1] - sy0
    p0 = (c0 * dx + s0 * dy, -s0 * dx + c0 * dy)
    x0 = np.array([c0, s0, sx0, sy0, p0[0], p0[1], th0])

    def dyn(x, u, xn):
        rc, rs, sx, sy = x[0], x[1], x[2], x[3]; th = x[6]
        Rc, Rs, Sx, Sy, Px, Py, Th = xn
        fc, fs, Fx, Fy = u[0], u[1], u[2], u[3]
        return [Sx - sx - a * (rc * Fx - rs * Fy), Sy - sy - a * (rs * Fx + rc * Fy), fs - b * (Px * Fy - Py * Fx),
                Rc - (rc * fc - rs * fs), Rs - (rs * fc + rc * fs), Th - th - fs]

    def seq(xn): return [xn[0] * xn[0] + xn[1] * xn[1] - 1]

    def cmd(x, u, xn):
        rc, rs, sx, sy, px, py = x[:6]; Rc, Rs, Sx, Sy, Px, Py = xn[:6]; Fx, Fy = u[2], u[3]
        wx0 = sx + rc * px - rs * py; wy0 = sy + rs * px + rc * py
        wx1 = Sx + Rc * Px - Rs * Py; wy1 = Sy + Rs * Px + Rc * Py
        return ((wx1 - wx0) * (1 / dt) + (rc * Fx - rs * Fy) * (1 / KV),
                (wy1 - wy0) * (1 / dt) + (rs * Fx + rc * Fy) * (1 / KV))

    def mode_rows(x, xn, u):
        P = (xn[4], xn[5]); P0 = (x[4], x[5]); F = (u[2], u[3]); lam = u[4:4 + nm]
        eq, ine = [], []
        for i, (ax, val, lo, hi, sg) in enumerate(FC):
            L = lam[i]; t = 1 - ax
            eq += [L * (P[ax] - val), L * F[t]]
            ine += [L * (P[t] - lo), L * (hi - P[t]), L * (sg * F[ax])]
            ine += [L * (sg_ * (P0[ax_] - v_)) for ax_, sg_, v_ in CL[FCELL[i]]]
        Lf = None
        for c, rows in enumerate(CL):
            L = lam[nf + c]; Lf = L if Lf is None else Lf + L
            ine += [L * (sg_ * (Q[ax_] - v_)) for Q in (P0, P) for ax_, sg_, v_ in rows]
        eq += [Lf * F[0], Lf * F[1]]
        return eq, ine

    def stage_eq(x, u, xn):
        lam = u[4:4 + nm]
        e = [u[0] * u[0] + u[1] * u[1] - 1] + [l * (1 - l) for l in lam] + [sum((l * l for l in lam[1:]), lam[0] * lam[0]) - 1]
        e += mode_rows(x, xn, u)[0]
        if implied: e += [lam[i] * lam[j] for i in range(nm) for j in range(i + 1, nm)]
        return e

    def stage_ineq(x, u, xn):
        ux, uy = cmd(x, u, xn)
        return [u[0] - fc_min] + mode_rows(x, xn, u)[1] + [umax - ux, umax + ux, umax - uy, umax + uy]

    xscale = np.array([1., 1., 0.4, 0.4, 0.7, 0.7, 3.3])
    def sin_(xn): return [1 - _sq(xn[i] * (1 / float(xscale[i]))) for i in range(2, 7)]
    def uin(u): return [1 - _sq(u[i] * (1 / F_max)) for i in (2, 3)]

    def cost(x, u, xn, k):
        Sx, Sy, Th = xn[2], xn[3], xn[6]
        q = 5 * (_sq(Sx) + _sq(Sy)) + wq * _sq(Th)
        ux, uy = cmd(x, u, xn)
        c = M * q + M * 0.01 * (_sq(ux) + _sq(uy))
        if k == N - 1: c = c + 80 * q
        return c * cscale

    uscale = np.r_[[1., 1., F_max, F_max], np.ones(nm)]
    o = StromOCP(name, 7, 4 + nm, N, xscale, uscale, dyn, seq, sin_, uin, x0, np.zeros(7), 1.,
                 dict(dt=dt, M=M, cscale=cscale, F_max=F_max, th0=th0, sx0=sx0, sy0=sy0, w_start=w_start, wq=wq,
                      groups=[('P', list(range(4, 4 + nm)))], modes=G['modes'] + G['cells_names'], n_contact=nf,
                      use_cells=True, umax=umax, faces=FC, cells=CL, face_cell=FCELL, ring=G['ring'],
                      knot_sets=knot_sets(G), pad_points=lambda x: [np.asarray(x, float)[4:6]],
                      x_names=['rc', 'rs', 'sx', 'sy', 'px', 'py', 'th'],
                      u_names=['fc', 'fs', 'Fx', 'Fy'] + [f'l{j}' for j in range(nm)]),
                 stage_eq=stage_eq, stage_ineq=stage_ineq, cost=cost)
    o.meta['witness'] = lambda: witness(o)
    return o


def witness(o, face=None, push_steps=3):
    """free moves along the ring of cells to the middle of a face, push into it for a few steps, idle (exact dynamics).
    Default face: T -> stem bottom (4), box -> left (3)."""
    m = o.meta; N, dt = o.N, m['dt']; nm = len(m['modes']); nf = m['n_contact']; CL = m['cells']; nc = len(CL)
    RING = m['ring']; FCELL = m['face_cell']
    a = dt / B_LIN; b = dt / B_ROT; vmax = 0.4
    face = (4 if nf == 8 else 3) if face is None else face
    X = np.zeros((N + 1, 7)); U = np.zeros((N, 4 + nm)); X[0] = o.x0; k = 0
    def w_of(x, p): return np.array([x[2] + x[0] * p[0] - x[1] * p[1], x[3] + x[1] * p[0] + x[0] * p[1]])
    def p_of(x, w):
        d = w - x[2:4]; return np.array([x[0] * d[0] + x[1] * d[1], -x[1] * d[0] + x[0] * d[1]])
    def move(target, c):
        nonlocal k
        x = X[k]; w0 = w_of(x, x[4:6]); w1 = w_of(x, target)
        n = int(np.ceil(np.abs(w1 - w0).max() / (vmax * dt))) or 1
        for j in range(1, n + 1):
            X[k + 1] = np.r_[x[:4], p_of(x, w0 + (w1 - w0) * j / n), x[6]]
            if j == n: X[k + 1, 4:6] = target
            U[k, 0] = 1.; U[k, 4 + nf + c] = 1.; k += 1
    def goto(target, tc):
        p = X[k, 4:6]
        cs = [c for c in range(nc) if PT.in_cell(CL[c], p)]
        c = min(cs, key=lambda c_: min((tc - c_) % nc, (c_ - tc) % nc))
        while c != tc:
            d = 1 if (tc - c) % nc <= (c - tc) % nc else -1
            v = np.array(RING[c] if d == 1 else RING[(c - 1) % nc]); move(v, c); c = (c + d) % nc
        move(np.asarray(target, float), tc)
    def push(mode, F, steps):
        nonlocal k
        for _ in range(steps):
            x = X[k]; rc, rs = x[0], x[1]; p = x[4:6]
            tau = p[0] * F[1] - p[1] * F[0]; fs = b * tau; fc = np.sqrt(1 - fs * fs)
            X[k + 1] = [rc * fc - rs * fs, rs * fc + rc * fs, x[2] + a * (rc * F[0] - rs * F[1]),
                        x[3] + a * (rs * F[0] + rc * F[1]), p[0], p[1], x[6] + fs]
            U[k, :4] = [fc, fs, F[0], F[1]]; U[k, 4 + mode] = 1.; k += 1
    ax, val, lo, hi, sg = m['faces'][face]
    tgt = np.zeros(2); tgt[ax] = val; tgt[1 - ax] = 0.5 * (lo + hi)
    F = np.zeros(2); F[ax] = sg * 1.0
    goto(tgt, FCELL[face]); push(face, F, push_steps)
    p = X[k, 4:6]; c = [c for c in range(nc) if PT.in_cell(CL[c], p)][0]
    while k < N:
        X[k + 1] = X[k]; U[k, 0] = 1.; U[k, 4 + nf + c] = 1.; k += 1
    return X, U


def seed_pose(seed, yaw):
    rng = np.random.default_rng(seed)
    sx, sy, th = rng.uniform([0.1, 0.05, -yaw], [0.3, 0.25, yaw])
    return float(sx), float(sy), float(th)


def push_t5_mj2(N=20, seed=-1, **kw):
    sx, sy, th = seed_pose(seed, 1.0) if seed >= 0 else (0.2, 0.15, 1.0)
    return push_poly(geom_T(), N, kw.pop('th0', th), kw.pop('sx0', sx), kw.pop('sy0', sy), PT.W_START, 100 * DT_TASK, 0.5,
                     name='push_t5_mj2', **kw)


def push_box_mj2(N=16, seed=-1, **kw):
    sx, sy, th = seed_pose(seed, 1.0) if seed >= 0 else (0.2, 0.15, 1.0)
    return push_poly(geom_box(), N, kw.pop('th0', th), kw.pop('sx0', sx), kw.pop('sy0', sy), (-0.1, -0.15), 80 * DT_TASK,
                     0.1, name='push_box_mj2', **kw)


NAMES = dict(push_t5_mj2=push_t5_mj2, push_box_mj2=push_box_mj2)


def register(PM):
    if getattr(PM, '_hp8_registered', False): return
    base = PM.make
    def make_(name, N=15, seed=-1, **kw):
        if name in NAMES: return NAMES[name](N=N, seed=seed, **kw)
        return base(name, N, seed, **kw)
    PM.make = make_; PM._hp8_registered = True
    for n, f in NAMES.items(): PM.MODELS[n] = f


def _register_now():
    import pop_models as PM
    register(PM)


if __name__ == '__main__':
    import incumbent as INC
    for name, N in (('push_t5_mj2', 20), ('push_box_mj2', 16)):
        for seed in [-1] + list(range(20)):
            o = NAMES[name](N=N, seed=seed)
            X, U = o.meta['witness']()
            rep = INC.generic_report(o, X, U, tol=1e-7)
            print(name, N, seed, rep['feasible'], f"{rep['max_constraint_violation']:.1e}", 'cost', round(INC.cost(o, X, U), 4))
