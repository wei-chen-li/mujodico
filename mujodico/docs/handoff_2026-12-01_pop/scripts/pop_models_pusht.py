"""A-T: SPOT's push_t re-parameterized to our MuJoCo PushT2d / PushT2dHard (handoff_2026-11-22/scripts/extra_tasks.py).

Parameter map (NOTES.md, section E1):
  T geometry  l = 0.06, rotation origin = the hinge (body origin): bar x in [-2l, 2l], y in [0.5l, 1.5l]; stem x in
              [-0.5l, 0.5l], y in [-2.5l, 0.5l]  (SPOT dc = 2.5 measured from the joint, not the COM).
  pusher      sphere r = 0.03 -> the pusher CENTRE lies on the T inflated by r; the two concave corners under the bar
              shrink the adjacent face extents by r. Contacts condim = 1: frictionless (as SPOT's pusher).
  object law  slide damping 20, hinge damping 0.4, no ground contact -> quasi-static viscous law
              ds/dt = F / 20 (world, at the joint), dyaw/dt = tau / 0.4 (tau about the joint; for a frictionless
              point force tau = p x F with p the pusher centre). Mass ~2.52 kg, I ~0.0197: lags 0.126 s / 0.049 s.
  pusher law  velocity actuator kv = 10, ctrl in [-0.5, 0.5]: in steady contact u = v_pusher + F / kv (F = force on
              the T). The abstract command u_k = (w_{k+1} - w_k) / dt + R_k F_k / kv is boxed to +-0.5 per axis.
  cost        task Q 5 (x^2 + y^2) + 0.5 yaw^2 per 0.05 s step, Qf = 80 Q, R = 0.01 |u|^2: abstract stage k carries
              M = dt / 0.05 copies of the running cost, the last stage adds Qf (the task horizon end = plan end).
  horizon     N abstract steps cover the whole 7 s (PushT2dHard H = 140): the approach from the pusher start
              (-0.1, -0.2) is in the plan through a FREE mode (force 0, position unconstrained; XFER routes it around
              the T). The 8 contact modes are SPOT's faces.

x = (rc, rs, sx, sy, px, py, th)   T yaw as (cos, sin) + the unwrapped yaw th (th' = th + fs, fs = sin of the step
                                   rotation; exact yaw cost), T position (joint), pusher centre in the T frame
u = (fc, fs, Fx, Fy, lam1..lam9)   step rotation (cos, sin), force on the T in the T frame, one-hot modes
modes 0..7 = SPOT faces 1..8 (top, right end, under right bar, stem right, stem bottom, stem left, under left bar,
left end), 8 = free.
"""
import os, sys
import numpy as np

TAP = '/storage/ice1/5/3/gchou3/tap_sos_jax_paper'
if TAP not in sys.path: sys.path.insert(0, TAP)
from tap_sos_jax.strom import StromOCP  # noqa: E402

L_T = 0.06; R_P = 0.03; B_LIN = 20.0; B_ROT = 0.4; KV = 10.0; UMAX = 0.5; DT_TASK = 0.05; H_TASK = 140
W_START = (-0.1, -0.2)
X1, X2, X3, X4 = -2 * L_T, -.5 * L_T, .5 * L_T, 2 * L_T
Y1, Y2, Y3 = -2.5 * L_T, .5 * L_T, 1.5 * L_T


def faces(r=R_P, eta=0.005):
    """Inflated faces: (normal axis 0=x/1=y, coordinate value, tangent lo, tangent hi, sign of the force component into
    the T (the component along the face normal axis must be >= 0 after multiplying by this sign))."""
    return [
        (1, Y3 + r, X1 + eta, X4 - eta, -1),        # 1 top: Fy <= 0
        (0, X4 + r, Y2 + eta, Y3 - eta, -1),        # 2 right end: Fx <= 0
        (1, Y2 - r, X3 + r + eta, X4 - eta, +1),    # 3 under right bar (concave corner at x3: shrink by r)
        (0, X3 + r, Y1 + eta, Y2 - r - eta, -1),    # 4 stem right (concave corner at y2)
        (1, Y1 - r, X2 + eta, X3 - eta, +1),        # 5 stem bottom
        (0, X2 - r, Y1 + eta, Y2 - r - eta, +1),    # 6 stem left
        (1, Y2 - r, X1 + eta, X2 - r - eta, +1),    # 7 under left bar
        (0, X1 - r, Y2 + eta, Y3 - eta, +1),        # 8 left end
    ]


def cells(r=R_P):
    """free cells: convex regions outside the inflated T (rows sign * (p[ax] - val) >= 0); ring order top, right,
    pocket right, bottom, pocket left, left. Consecutive cells share the vertex RING[i]."""
    return [[(1, +1, Y3 + r)], [(0, +1, X4 + r)], [(0, +1, X3 + r), (1, -1, Y2 - r)], [(1, -1, Y1 - r)],
            [(0, -1, X2 - r), (1, -1, Y2 - r)], [(0, -1, X1 - r)]]


FACE_CELL = [0, 1, 2, 2, 3, 4, 4, 5]
RING = [(X4 + R_P, Y3 + R_P), (X4 + R_P, Y2 - R_P), (X3 + R_P, Y1 - R_P), (X2 - R_P, Y1 - R_P), (X1 - R_P, Y2 - R_P),
        (X1 - R_P, Y3 + R_P)]   # vertex between cell i and cell i + 1 (mod 6)


def _sq(p): return p * p


def push_t_mj(N=28, th0=1.0, sx0=0.2, sy0=0.15, T=H_TASK * DT_TASK, F_max=4.0, cscale=0.1, eta=0.005, fc_min=0.7,
              implied=True, name='push_t_mj', use_cells=False, umax=UMAX):
    dt = T / N; M = dt / DT_TASK; a = dt / B_LIN; b = dt / B_ROT
    FC = faces(R_P, eta); CL = cells() if use_cells else None; nm = len(FC) + (len(CL) if use_cells else 1)
    c0, s0 = np.cos(th0), np.sin(th0)
    dx, dy = W_START[0] - sx0, W_START[1] - sy0
    p0 = (c0 * dx + s0 * dy, -s0 * dx + c0 * dy)         # pusher start in the T frame
    x0 = np.array([c0, s0, sx0, sy0, p0[0], p0[1], th0])

    def dyn(x, u, xn):
        rc, rs, sx, sy = x[0], x[1], x[2], x[3]; th = x[6]
        Rc, Rs, Sx, Sy, Px, Py, Th = xn
        fc, fs, Fx, Fy = u[0], u[1], u[2], u[3]
        return [Sx - sx - a * (rc * Fx - rs * Fy), Sy - sy - a * (rs * Fx + rc * Fy), fs - b * (Px * Fy - Py * Fx),
                Rc - (rc * fc - rs * fs), Rs - (rs * fc + rc * fs), Th - th - fs]

    def seq(xn): return [xn[0] * xn[0] + xn[1] * xn[1] - 1]

    def cmd(x, u, xn):
        """abstract velocity command (world) of step k: pusher displacement / dt + world force / kv."""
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
            eq += [L * (P[ax] - val), L * F[t]]                       # on the face; frictionless (no tangential force)
            ine += [L * (P[t] - lo), L * (hi - P[t]), L * (sg * F[ax])]  # inside the face extent; pushes into the T
            if use_cells:                                             # step start in the face's free cell (no path through the T)
                ine += [L * (sg_ * (P0[ax_] - v_)) for ax_, sg_, v_ in CL[FACE_CELL[i]]]
        if use_cells:
            Lf = lam[len(FC)]
            for c, rows in enumerate(CL):
                L = lam[len(FC) + c]
                if c: Lf = Lf + L
                ine += [L * (sg_ * (Q[ax_] - v_)) for Q in (P0, P) for ax_, sg_, v_ in rows]   # both ends in cell c
        else:
            Lf = lam[nm - 1]
        eq += [Lf * F[0], Lf * F[1]]                                  # free: no force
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
        q = 5 * (_sq(Sx) + _sq(Sy)) + 0.5 * _sq(Th)
        ux, uy = cmd(x, u, xn)
        c = M * q + M * 0.01 * (_sq(ux) + _sq(uy))
        if k == N - 1: c = c + 80 * q
        return c * cscale

    uscale = np.r_[[1., 1., F_max, F_max], np.ones(nm)]
    o = StromOCP(name, 7, 4 + nm, N, xscale, uscale, dyn, seq, sin_, uin, x0, np.zeros(7), 1.,
                 dict(dt=dt, M=M, cscale=cscale, F_max=F_max, eta=eta, th0=th0, sx0=sx0, sy0=sy0, w_start=W_START,
                      groups=[('P', list(range(4, 4 + nm)))],
                      modes=['top', 'rend', 'urbar', 'sright', 'sbot', 'sleft', 'ulbar', 'lend'] +
                            (['f_top', 'f_right', 'f_pockR', 'f_bot', 'f_pockL', 'f_left'] if use_cells else ['free']),
                      n_contact=len(FC), use_cells=use_cells, umax=umax,
                      faces=FC, x_names=['rc', 'rs', 'sx', 'sy', 'px', 'py', 'th'],
                      u_names=['fc', 'fs', 'Fx', 'Fy'] + [f'l{j}' for j in range(nm)]),
                 stage_eq=stage_eq, stage_ineq=stage_ineq, cost=cost)
    o.meta['witness'] = lambda: (push_t_mj_witness_cells(o) if use_cells else push_t_mj_witness(o))
    return o


def push_t_mj_witness(o):
    """Hand-written plan: free approach to the stem bottom (face 5) in a straight line, push along the body +y,
    then go free again, reach the right end (face 2) and turn the T, then idle. Exact dynamics in floating point."""
    m = o.meta; N, dt = o.N, m['dt']; nm = len(m['faces']) + 1
    a = dt / B_LIN; b = dt / B_ROT
    X = np.zeros((N + 1, 7)); U = np.zeros((N, 4 + nm)); X[0] = o.x0
    def w_of(x): return np.array([x[2] + x[0] * x[4] - x[1] * x[5], x[3] + x[1] * x[4] + x[0] * x[5]])
    def p_of(x, w):
        d = w - x[2:4]; return np.array([x[0] * d[0] + x[1] * d[1], -x[1] * d[0] + x[0] * d[1]])
    k = 0
    def free_to(target_p, vmax=0.45):
        """free steps in a straight world line to body point target_p (T static)."""
        nonlocal k
        x = X[k]; w0 = w_of(x); w1 = w_of(np.r_[x[:4], target_p, x[6]])
        n = int(np.ceil(np.abs(w1 - w0).max() / (vmax * dt))) or 1
        for j in range(1, n + 1):
            wj = w0 + (w1 - w0) * j / n
            X[k + 1] = np.r_[x[:4], p_of(x, wj), x[6]]; U[k, 0] = 1.; U[k, 4 + nm - 1] = 1.; k += 1
    def push(mode, p, F, steps):
        nonlocal k
        for _ in range(steps):
            x = X[k]; rc, rs = x[0], x[1]
            tau = p[0] * F[1] - p[1] * F[0]; fs = b * tau; fc = np.sqrt(1 - fs * fs)
            X[k + 1] = [rc * fc - rs * fs, rs * fc + rc * fs, x[2] + a * (rc * F[0] - rs * F[1]),
                        x[3] + a * (rs * F[0] + rc * F[1]), p[0], p[1], x[6] + fs]
            U[k, :4] = [fc, fs, F[0], F[1]]; U[k, 4 + mode] = 1.; k += 1
    f5 = m['faces'][4]; f2 = m['faces'][1]
    free_to(np.array([0.0, f5[1]]))
    push(4, (0.0, f5[1]), (0.0, 1.0), 4)
    free_to(np.array([f2[1] + 0.05, 0.06]))        # back off to the right of the right end
    free_to(np.array([f2[1], 0.06]))
    push(1, (f2[1], 0.06), (-1.0, 0.0), 4)
    while k < N:                                    # idle in free mode
        X[k + 1] = X[k]; U[k, 0] = 1.; U[k, 4 + nm - 1] = 1.; k += 1
    return X, U


def in_cell(rows, p, tol=1e-12):
    return all(sg * (p[ax] - v) >= -tol for ax, sg, v in rows)


def push_t_mj_witness_cells(o):
    """Witness for the cell model: free moves walk the ring of cells (shared vertices), push on the stem bottom (face
    5), walk to the right end (face 2), turn the T, idle. Exact dynamics in floating point."""
    m = o.meta; N, dt = o.N, m['dt']; nm = len(m['modes']); nf = m['n_contact']; CL = cells()
    a = dt / B_LIN; b = dt / B_ROT; vmax = 0.4
    X = np.zeros((N + 1, 7)); U = np.zeros((N, 4 + nm)); X[0] = o.x0; k = 0
    def w_of(x, p): return np.array([x[2] + x[0] * p[0] - x[1] * p[1], x[3] + x[1] * p[0] + x[0] * p[1]])
    def p_of(x, w):
        d = w - x[2:4]; return np.array([x[0] * d[0] + x[1] * d[1], -x[1] * d[0] + x[0] * d[1]])
    def move(target, c):
        """free steps in cell c (current p and target both in it), straight in the world (T static)."""
        nonlocal k
        x = X[k]; w0 = w_of(x, x[4:6]); w1 = w_of(x, target)
        n = int(np.ceil(np.abs(w1 - w0).max() / (vmax * dt))) or 1
        for j in range(1, n + 1):
            X[k + 1] = np.r_[x[:4], p_of(x, w0 + (w1 - w0) * j / n), x[6]]
            if j == n: X[k + 1, 4:6] = target
            U[k, 0] = 1.; U[k, 4 + nf + c] = 1.; k += 1
    def goto(target, tc):
        p = X[k, 4:6]
        cs = [c for c in range(6) if in_cell(CL[c], p)]
        c = min(cs, key=lambda c_: min((tc - c_) % 6, (c_ - tc) % 6))
        while c != tc:
            d = 1 if (tc - c) % 6 <= (c - tc) % 6 else -1
            v = np.array(RING[c] if d == 1 else RING[(c - 1) % 6]); move(v, c); c = (c + d) % 6
        move(np.asarray(target, float), tc)
    def push(mode, F, steps):
        nonlocal k
        for _ in range(steps):
            x = X[k]; rc, rs = x[0], x[1]; p = x[4:6]
            tau = p[0] * F[1] - p[1] * F[0]; fs = b * tau; fc = np.sqrt(1 - fs * fs)
            X[k + 1] = [rc * fc - rs * fs, rs * fc + rc * fs, x[2] + a * (rc * F[0] - rs * F[1]),
                        x[3] + a * (rs * F[0] + rc * F[1]), p[0], p[1], x[6] + fs]
            U[k, :4] = [fc, fs, F[0], F[1]]; U[k, 4 + mode] = 1.; k += 1
    f5, f2 = m['faces'][4], m['faces'][1]
    goto((0.0, f5[1]), FACE_CELL[4]); push(4, (0.0, 1.0), 3)
    goto((f2[1], 0.06), FACE_CELL[1]); push(1, (-1.0, 0.0), 3)
    p = X[k, 4:6]; c = [c for c in range(6) if in_cell(CL[c], p)][0]
    while k < N:
        X[k + 1] = X[k]; U[k, 0] = 1.; U[k, 4 + nf + c] = 1.; k += 1
    return X, U


def seed_kw(seed, yaw=2.6):
    """PushT2dHard seed -> T start pose (extra_tasks.PushT2d.__init__: rng.uniform([0.1, 0.05, -YAW], [0.3, 0.25, YAW]))."""
    rng = np.random.default_rng(seed)
    sx, sy, th = rng.uniform([0.1, 0.05, -yaw], [0.3, 0.25, yaw])
    return dict(sx0=float(sx), sy0=float(sy), th0=float(th))


NAMES = dict(push_t_mj=(push_t_mj, 2.6), push_t_mj_easy=(push_t_mj, 1.0), push_t_mj2=(push_t_mj, 2.6))
NAME_KW = dict(push_t_mj2=dict(use_cells=True, umax=0.45))


def make(name, N=28, seed=-1, **kw):
    fn, yaw = NAMES[name]
    for k_, v_ in NAME_KW.get(name, {}).items(): kw.setdefault(k_, v_)
    if seed >= 0:
        for k_, v_ in seed_kw(seed, yaw).items(): kw.setdefault(k_, v_)
    return fn(N=N, name=name, **kw)


def register(PM):
    """Hook for pop_models (one try/except import at its end): pop_models.make dispatches our names with the seed."""
    if getattr(PM, '_pusht_registered', False): return
    base = PM.make
    def make_(name, N=15, seed=-1, **kw):
        if name in NAMES: return make(name, N, seed, **kw)
        return base(name, N, seed, **kw)
    PM.make = make_; PM._pusht_registered = True
    for n in NAMES: PM.MODELS[n] = lambda N=28, _n=n, **kw: make(_n, N, -1, **kw)


if __name__ == '__main__':
    import incumbent as INC
    for N in (20, 28):
        for seed in (-1, 0, 4) + tuple(range(30)) * (N == 28):
            o = make('push_t_mj2', N, seed)
            X, U = o.meta['witness']()
            rep = INC.generic_report(o, X, U, tol=1e-7)
            print(N, seed, rep, 'cost', round(INC.cost(o, X, U), 4), 'x0', np.round(o.x0, 3))
