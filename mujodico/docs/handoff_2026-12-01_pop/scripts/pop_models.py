"""R2P abstract contact-centric POP models (HANDOFF_relax_round.md section 2.2-2.4).

Every model is a tap_sos_jax StromOCP (imported from tap_sos_jax_paper; no edit there). Constraint callbacks take
lists of Poly (relaxation), casadi SX (mode-fixed NLP) or floats (checks), so only + - * and python floats are used.

meta['groups'] = list of (name, [u indices of the one-hot mode variables of one robot contact point]); meta['modes'] =
mode names per group; meta['witness'] = function returning a hand-written feasible (X, U).

M1a pinch_lift (planar pinch plane: y = jaw axis, z = up; the cube translates only)
  x = (cy, cz, yL, yR, zw)        cube centre; left (+y) pad y, right (-y) pad y; wrist height (pad point z = zw - D)
  u = (fLy, fLz, fRy, fRz, lamL[6], lamR[6])   forces of the pads ON the cube (world), one-hot modes per pad
  modes per pad: 0 contact +y face, 1 contact -y face, 2 contact top, 3 free +y cell, 4 free -y cell, 5 free top cell
  table: N = m g - fLz - fRz >= 0, N (cz - h) = 0, cz >= h, |T| <= mu_t N with T = -(fLy + fRy), N (cy' - cy) = 0
"""
import os, sys
import numpy as np

TAP = '/storage/ice1/5/3/gchou3/tap_sos_jax_paper'
if TAP not in sys.path: sys.path.insert(0, TAP)
from tap_sos_jax.strom import StromOCP  # noqa: E402

# gripper / cube constants (handoff_2026-11-23_bench embodiments.py, bench_tasks.py)
H_CUBE = 0.025
R_PAD = 0.006
PAD_D = 0.045           # lowest pad sphere centre below the wrist origin
STROKE = 0.0425         # per-jaw travel
ZW_MIN = 0.051          # wrist floor (PAD_LOW)
MU_PAD = 1.2            # max(pad 1.2, cube 0.8)
MU_TABLE = 0.7          # corner spheres (default 0.7) vs table 0.6
MASS = 0.1
G = 9.81

F = float


def _sq(p): return p * p


def pinch_lift(N=15, cy0=0.0, wy0=-0.08, lift=0.08, margin=0.3, dmax=0.05, fmax=4.0, T=2.5, tilt=False, kap=0.0,
               implied=True, name='pinch_lift', pad_dz=0.0):
    """M1a. margin: friction cone uses mu/(1+margin) (D-margin). dmax: per-step displacement bound of pads / wrist
    (D-speed). kap: complementarity rows = kap instead of 0 (KAP flag; 0 = exact).
    Coordinates are cube-relative by default (cube at y = cy0 = 0, wrist start at y = wy0): the seed then enters only x0,
    so one compiled x0-pinned relaxation (ipm_mpc.MPCSolver) serves every seed. The wrist-y R term (1e-2) is dropped."""
    if tilt: raise NotImplementedError('M1b')
    h = H_CUBE; Hc = h + R_PAD; mu = MU_PAD / (1 + margin); mg = MASS * G
    zg = h + lift; wq = 50.0 / N
    nx, nu = 5, 16
    # face data: (normal, tangent) for +y, -y, top
    faces = [((1., 0.), (0., 1.)), ((-1., 0.), (0., 1.)), ((0., 1.), (1., 0.))]

    def pad_rows(i, x, u, xn):
        """equalities, inequalities of pad i (0 = left, 1 = right)."""
        cy, cz, yL, yR, zw = x; Cy, Cz, YL, YR, ZW = xn
        py, Py = (yL, YL) if i == 0 else (yR, YR)
        r0 = (py - cy, zw - PAD_D - cz); r1 = (Py - Cy, ZW - PAD_D - Cz)
        fy, fz = u[2 * i], u[2 * i + 1]
        lam = u[4 + 6 * i: 10 + 6 * i]
        eq, ine = [], []
        for j, (n, t) in enumerate(faces):
            g0 = n[0] * r0[0] + n[1] * r0[1] - Hc; g1 = n[0] * r1[0] + n[1] * r1[1] - Hc
            t0 = t[0] * r0[0] + t[1] * r0[1]; t1 = t[0] * r1[0] + t[1] * r1[1]
            fn = -(n[0] * fy + n[1] * fz); ft = t[0] * fy + t[1] * fz
            L = lam[j]
            eq += [L * g0 - kap, L * g1 - kap, L * (t1 - t0)]                     # on face at both ends, stick
            hu = h - pad_dz if j < 2 else h                                     # pad_dz: the upper pad sphere (pad_dz above) on the side face too
            ine += [L * (hu - t0), L * (h + t0), L * (hu - t1), L * (h + t1),     # inside the face
                    L * (mu * fn - ft), L * (mu * fn + ft)]                       # friction cone
            Lf = lam[3 + j]
            ine += [Lf * g0, Lf * g1]                                             # free: in cell j at both ends
        sf = lam[3] + lam[4] + lam[5]
        eq += [sf * fy, sf * fz]                                                  # free: no force
        eq += [l * (1 - l) for l in lam] + [sum((l * l for l in lam[1:]), lam[0] * lam[0]) - 1]
        if implied: eq += [lam[a] * lam[b] for a in range(6) for b in range(a + 1, 6)]
        return eq, ine

    def dyn(x, u, xn):
        cy, cz = x[0], x[1]; Cy, Cz = xn[0], xn[1]
        Nn = mg - u[1] - u[3]
        return [Nn * (Cz - h) - kap, Nn * (Cy - cy)]

    def seq(xn): return []

    def sin_(xn):
        cy, cz, yL, yR, zw = xn
        q2 = yL - yR - 2 * R_PAD                         # opening between pad surfaces = 2 q (symmetric jaws)
        return [cz - h, 0.3 - cz, 1 - _sq(cy * (1 / 0.3)), 1 - _sq(yL * (1 / 0.35)), 1 - _sq(yR * (1 / 0.35)),
                zw - ZW_MIN, 0.35 - zw, q2, 2 * STROKE - q2]

    def uin(u):
        return [1 - _sq(u[i] * (1 / fmax)) for i in range(4)]

    def stage_eq(x, u, xn):
        e0, _ = pad_rows(0, x, u, xn); e1, _ = pad_rows(1, x, u, xn)
        return e0 + e1

    def stage_ineq(x, u, xn):
        _, i0 = pad_rows(0, x, u, xn); _, i1 = pad_rows(1, x, u, xn)
        Nn = mg - u[1] - u[3]; Tt = -(u[0] + u[2])
        mv = [1 - _sq((xn[i] - x[i]) * (1 / dmax)) for i in (2, 3, 4)]
        return i0 + i1 + [Nn, MU_TABLE * Nn - Tt, MU_TABLE * Nn + Tt] + mv

    def cost(x, u, xn, k):
        w = wq * (1 + (40. if k == N - 1 else 0.))
        cy, cz, yL, yR, zw = xn
        c = w * 100 * (_sq(cy - cy0) + _sq(cz - zg))
        q = (yL - yR) * 0.5 - R_PAD
        c = c + wq * (1e-2 * _sq(zw - 0.15) + 2e-1 * _sq(q - 0.04))
        return c

    x0 = np.array([cy0, h, wy0 + 0.04 + R_PAD, wy0 - 0.04 - R_PAD, 0.15])
    xscale = np.array([0.3, 0.3, 0.35, 0.35, 0.35]); uscale = np.r_[[fmax] * 4, [1.] * 12]
    o = StromOCP(name, nx, nu, N, xscale, uscale, dyn, seq, sin_, uin, x0, np.zeros(nx), 1.,
                 dict(dt=T / N, cy0=cy0, wy0=wy0, zg=zg, mu=mu, mg=mg, Hc=Hc, kap=kap, margin=margin,
                      groups=[('L', list(range(4, 10))), ('R', list(range(10, 16)))],
                      modes=['c+y', 'c-y', 'ctop', 'f+y', 'f-y', 'ftop'], x_names=['cy', 'cz', 'yL', 'yR', 'zw'], knot_sets=pinch_knot_sets(pad_dz=pad_dz),
                      pad_points=lambda x: [(x[2] - x[0], x[4] - PAD_D - x[1]), (x[3] - x[0], x[4] - PAD_D - x[1])],
                      u_names=['fLy', 'fLz', 'fRy', 'fRz'] + [f'lL{j}' for j in range(6)] + [f'lR{j}' for j in range(6)]),
                 stage_eq=stage_eq, stage_ineq=stage_ineq, cost=cost)
    o.meta['witness'] = lambda: pinch_lift_witness(o)
    return o


def pinch_tilt(N=15, cy0=0.0, wy0=-0.08, lift=0.08, margin=0.3, dmax=0.05, fmax=4.0, T=2.5, cmin=0.7, wrot=1.0,
               implied=True, name='pinch_tilt'):
    """M1b: M1a + cube tilt about the jaw-plane normal, two bottom corners against the table (torque balance).
    x = (cy, cz, c, s, aLy, aLz, aRy, aRz, zw): cube pose (centre, cos, sin of the tilt); pad points in the CUBE frame;
        wrist height. World pad points: w = c + R a, both at height zw - D (state equalities).
    u = (pLy, pLz, pRy, pRz, lamL[6], lamR[6], N1, N2, T1, T2): pad forces on the cube in the CUBE frame, modes (as
        M1a, in the cube frame), corner normal / tangential forces (world z / y) at the bottom corners (-h, -h), (+h, -h).
    Quasi-static balance (force y, z and torque) at the end of each step. Every inequality has degree <= 2."""
    h = H_CUBE; Hc = h + R_PAD; mu = MU_PAD / (1 + margin); mg = MASS * G
    zg = h + lift; wq = 50.0 / N
    nx, nu = 9, 20
    faces = [((1., 0.), (0., 1.)), ((-1., 0.), (0., 1.)), ((0., 1.), (1., 0.))]
    corners = [(-h, -h), (h, -h)]

    def world(x, i):
        cy, cz, c, s = x[0], x[1], x[2], x[3]; ay, az = x[4 + 2 * i], x[5 + 2 * i]
        return cy + c * ay - s * az, cz + s * ay + c * az

    def corner(x, j):
        cy, cz, c, s = x[0], x[1], x[2], x[3]; by, bz = corners[j]
        return cy + c * by - s * bz, cz + s * by + c * bz

    def pad_rows(i, x, u, xn):
        a0 = (x[4 + 2 * i], x[5 + 2 * i]); a1 = (xn[4 + 2 * i], xn[5 + 2 * i])
        fy, fz = u[2 * i], u[2 * i + 1]; lam = u[4 + 6 * i: 10 + 6 * i]
        eq, ine = [], []
        for j, (n, t) in enumerate(faces):
            g0 = n[0] * a0[0] + n[1] * a0[1] - Hc; g1 = n[0] * a1[0] + n[1] * a1[1] - Hc
            t0 = t[0] * a0[0] + t[1] * a0[1]; t1 = t[0] * a1[0] + t[1] * a1[1]
            fn = -(n[0] * fy + n[1] * fz); ft = t[0] * fy + t[1] * fz; L = lam[j]
            eq += [L * g0, L * g1, L * (t1 - t0)]
            ine += [L * (h - t0), L * (h + t0), L * (h - t1), L * (h + t1), L * (mu * fn - ft), L * (mu * fn + ft)]
            Lf = lam[3 + j]; ine += [Lf * g0, Lf * g1]
        sf = lam[3] + lam[4] + lam[5]
        eq += [sf * fy, sf * fz]
        eq += [l * (1 - l) for l in lam] + [sum((l * l for l in lam[1:]), lam[0] * lam[0]) - 1]
        if implied: eq += [lam[a] * lam[b] for a in range(6) for b in range(a + 1, 6)]
        return eq, ine

    def dyn(x, u, xn):
        c, s = xn[2], xn[3]
        pL = (u[0], u[1]); pR = (u[2], u[3]); N1, N2, T1, T2 = u[16], u[17], u[18], u[19]
        Fy = c * pL[0] - s * pL[1] + c * pR[0] - s * pR[1] + T1 + T2
        Fz = s * pL[0] + c * pL[1] + s * pR[0] + c * pR[1] + N1 + N2 - mg
        tq = (xn[4] * pL[1] - xn[5] * pL[0]) + (xn[6] * pR[1] - xn[7] * pR[0])   # cube frame: a x p (rotation invariant)
        for j, (Nj, Tj) in enumerate(((N1, T1), (N2, T2))):
            by, bz = corners[j]; ry = c * by - s * bz; rz = s * by + c * bz
            tq = tq + ry * Nj - rz * Tj
        rows = [Fy, Fz, tq]
        for j, Nj in enumerate((N1, N2)):
            y1, z1 = corner(xn, j); y0, _ = corner(x, j)
            rows += [Nj * z1, Nj * (y1 - y0)]                 # contact only on the table; no sliding while loaded
        return rows

    def seq(xn):
        yL, zL = world(xn, 0); yR, zR = world(xn, 1)
        return [xn[2] * xn[2] + xn[3] * xn[3] - 1, zL - (xn[8] - PAD_D), zR - (xn[8] - PAD_D)]

    def sin_(xn):
        yL, _ = world(xn, 0); yR, _ = world(xn, 1)
        q2 = yL - yR - 2 * R_PAD
        out = [xn[1] - 0.005, 0.3 - xn[1], 1 - _sq(xn[0] * (1 / 0.3)), xn[2] - cmin, 1 - _sq(xn[3])]
        out += [1 - _sq(xn[i] * (1 / 0.35)) for i in range(4, 8)]
        out += [xn[8] - ZW_MIN, 0.35 - xn[8], q2, 2 * STROKE - q2]
        out += [corner(xn, j)[1] for j in range(2)]
        return out

    def uin(u):
        return [1 - _sq(u[i] * (1 / fmax)) for i in range(4)] + [u[16], u[17], 1 - _sq(u[16] * (1 / 2.0)), 1 - _sq(u[17] * (1 / 2.0)),
                                                                  1 - _sq(u[18] * (1 / 2.0)), 1 - _sq(u[19] * (1 / 2.0))]

    def stage_eq(x, u, xn):
        e0, _ = pad_rows(0, x, u, xn); e1, _ = pad_rows(1, x, u, xn)
        return e0 + e1

    def stage_ineq(x, u, xn):
        _, i0 = pad_rows(0, x, u, xn); _, i1 = pad_rows(1, x, u, xn)
        N1, N2, T1, T2 = u[16], u[17], u[18], u[19]
        fr = [MU_TABLE * N1 - T1, MU_TABLE * N1 + T1, MU_TABLE * N2 - T2, MU_TABLE * N2 + T2]
        mv = []
        for i in range(2):
            d = world(xn, i)[0] - world(x, i)[0]; mv += [dmax - d, dmax + d]
        mv += [1 - _sq((xn[i] - x[i]) * (1 / dmax)) for i in (0, 1, 8)]       # cube and wrist per-step displacement
        return i0 + i1 + fr + mv

    def cost(x, u, xn, k):
        w = wq * (1 + (40. if k == N - 1 else 0.))
        yL, _ = world(xn, 0); yR, _ = world(xn, 1)
        c = w * (100 * (_sq(xn[0] - cy0) + _sq(xn[1] - zg)) + wrot * _sq(xn[3]))
        q = (yL - yR) * 0.5 - R_PAD
        return c + wq * (1e-2 * _sq(xn[8] - 0.15) + 2e-1 * _sq(q - 0.04))

    pz = 0.15 - PAD_D - h
    x0 = np.array([cy0, h, 1., 0., wy0 + 0.04 + R_PAD - cy0, pz, wy0 - 0.04 - R_PAD - cy0, pz, 0.15])
    xscale = np.array([0.3, 0.3, 1., 1., 0.35, 0.35, 0.35, 0.35, 0.35])
    uscale = np.r_[[fmax] * 4, [1.] * 12, [2.] * 4]
    o = StromOCP(name, nx, nu, N, xscale, uscale, dyn, seq, sin_, uin, x0, np.zeros(nx), 1.,
                 dict(dt=T / N, cy0=cy0, wy0=wy0, zg=zg, mu=mu, mg=mg, Hc=Hc, margin=margin,
                      groups=[('L', list(range(4, 10))), ('R', list(range(10, 16)))],
                      modes=['c+y', 'c-y', 'ctop', 'f+y', 'f-y', 'ftop'], x_names=['cy', 'cz', 'c', 's', 'aLy', 'aLz', 'aRy', 'aRz', 'zw'],
                      knot_sets=pinch_knot_sets(), pad_points=lambda x: [(x[4], x[5]), (x[6], x[7])]),
                 stage_eq=stage_eq, stage_ineq=stage_ineq, cost=cost)
    o.meta['witness'] = lambda: pinch_tilt_witness(o)
    o.meta['to_pinch'] = lambda X: tilt_to_pinch(X)
    return o


def tilt_to_pinch(X):
    """(N+1, 9) tilt-model states -> (N+1, 5) pinch states (cy, cz, yL, yR, zw) for XFER, plus the tilt angle."""
    X = np.asarray(X); c, s = X[:, 2], X[:, 3]
    yL = X[:, 0] + c * X[:, 4] - s * X[:, 5]; yR = X[:, 0] + c * X[:, 6] - s * X[:, 7]
    return np.stack([X[:, 0], X[:, 1], yL, yR, X[:, 8]], 1), np.arctan2(s, c)


def pinch_tilt_witness(o):
    """The M1a witness written in M1b coordinates (no tilt; corners share the weight before the lift)."""
    m = o.meta; h = H_CUBE
    oa = pinch_lift(N=o.N, cy0=m['cy0'], wy0=m['wy0'], margin=m['margin'])
    Xa, Ua = pinch_lift_witness(oa)
    X = np.zeros((o.N + 1, 9)); U = np.zeros((o.N, 20))
    X[:, 0], X[:, 1], X[:, 2] = Xa[:, 0], Xa[:, 1], 1.
    X[:, 4] = Xa[:, 2] - Xa[:, 0]; X[:, 5] = Xa[:, 4] - PAD_D - Xa[:, 1]
    X[:, 6] = Xa[:, 3] - Xa[:, 0]; X[:, 7] = X[:, 5]; X[:, 8] = Xa[:, 4]
    U[:, :16] = Ua
    for k in range(o.N):
        if X[k + 1, 1] - h < 1e-12:
            Nt = m['mg'] - Ua[k, 1] - Ua[k, 3]; U[k, 16] = U[k, 17] = Nt / 2
    return X, U


def pinch_knot_sets(Hc=H_CUBE + R_PAD, h=H_CUBE, pad_dz=0.0):
    """Per mode, the set of pad points r (relative to the cube, cube frame) allowed at a knot, as (A_eq, b_eq, A_ub, b_ub)
    with A r = b / A r <= b: contact j = on face j inside its bounds; free j = in the half-space of cell j (section 2.2)."""
    faces = [((1., 0.), (0., 1.)), ((-1., 0.), (0., 1.)), ((0., 1.), (1., 0.))]
    out = []
    for j, (n, t) in enumerate(faces): out.append(([n], [Hc], [t, [-t[0], -t[1]]], [h - (pad_dz if j < 2 else 0.0), h]))
    for n, t in faces: out.append(([], [], [[-n[0], -n[1]]], [-Hc]))
    return out


# ------------------------------------------------------------------------------------------------- M3 grip3d
GRIP3D_MODES = ['c+x', 'c-x', 'c+y', 'c-y', 'f+x', 'f-x', 'f+y', 'f-y', 'ftop']
_SIDE = [((1., 0., 0.), (0., 1., 0.)), ((-1., 0., 0.), (0., 1., 0.)), ((0., 1., 0.), (1., 0., 0.)), ((0., -1., 0.), (1., 0., 0.))]


def grip3d_knot_sets(Hc=H_CUBE + R_PAD, h=H_CUBE, pad_dz=0.02):
    """knot sets in 3D pad-point coordinates r (cube frame): contact with side face j = on the face, horizontal |t.r| <= h,
    -h <= r_z <= h - pad_dz (both pad spheres on the face); free j = in the half-space of face j (j = 4: above the top)."""
    out = []
    for n, t in _SIDE:
        out.append(([list(n)], [Hc], [list(t), [-v for v in t], [0, 0, 1], [0, 0, -1]], [h, h, h - pad_dz, h]))
    for n, t in _SIDE:
        out.append(([], [], [[-v for v in n]], [-Hc]))
    out.append(([], [], [[0, 0, -1]], [-Hc]))
    return out


def grip3d(N=12, wx0=-0.10, wy0=-0.08, psi0=0.0, lift=0.08, margin=0.3, dmax=0.03, fmax=4.0, T=2.5, pad_dz=0.02,
           tau_k=0.03, implied=True, name='grip3d'):
    """M3: 3D parallel-jaw grasp of a translating cube (cube frame: cube yaw 0, start at the origin on the table).
    x = (cx, cy, cz, xL, yL, xR, yR, zw): cube centre; pad points (x, y) of the left (+y jaw) and right pads; wrist height
        (pad points at zw - PAD_D). The jaw axis is pL - pR (no yaw variable): |pL - pR| inside the jaw stroke.
    u = (fL[3], fR[3], lamL[9], lamR[9], tau[3]): pad forces on the cube (cube frame), modes (GRIP3D_MODES), table torque
        on the cube, bounded by tau_k * N (the table supports torque only in proportion to its load).
    Quasi-static force and torque balance (about the cube centre). Pyramidal cones (as MuJoCo), mu / (1 + margin).
    Start: wrist at (wx0, wy0) relative to the cube, jaw axis at yaw psi0 relative to the cube, jaws open 4 cm, 15 cm up."""
    h = H_CUBE; Hc = h + R_PAD; mu = MU_PAD / (1 + margin); mg = MASS * G; zg = h + lift; wq = 50.0 / N
    nx, nu, M = 8, 27, 9

    def pads(x):
        z = x[7] - PAD_D
        return (x[3], x[4], z), (x[5], x[6], z)

    def pad_rows(i, x, u, xn):
        p0, p1 = pads(x)[i], pads(xn)[i]
        r0 = [p0[a] - x[a] for a in range(3)]; r1 = [p1[a] - xn[a] for a in range(3)]
        f = u[3 * i: 3 * i + 3]; lam = u[6 + M * i: 6 + M * (i + 1)]
        dot = lambda a, b: a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
        eq, ine = [], []
        for j, (n, t) in enumerate(_SIDE):
            L = lam[j]; g0 = dot(n, r0) - Hc; g1 = dot(n, r1) - Hc
            th0, th1 = dot(t, r0), dot(t, r1)
            fn = -dot(n, f); fh = dot(t, f); fz = f[2]
            eq += [L * g0, L * g1, L * (th1 - th0), L * (r1[2] - r0[2])]          # on face at both ends, stick
            ine += [L * (h - th0), L * (h + th0), L * (h - th1), L * (h + th1),
                    L * (h - pad_dz - r0[2]), L * (h + r0[2]), L * (h - pad_dz - r1[2]), L * (h + r1[2]),
                    L * (mu * fn - fh), L * (mu * fn + fh), L * (mu * fn - fz), L * (mu * fn + fz)]
            Lf = lam[4 + j]; ine += [Lf * g0, Lf * g1]
        Lt = lam[8]; ine += [Lt * (r0[2] - Hc), Lt * (r1[2] - Hc)]
        sf = lam[4] + lam[5] + lam[6] + lam[7] + lam[8]
        eq += [sf * f[0], sf * f[1], sf * f[2]]
        eq += [l * (1 - l) for l in lam] + [sum((l * l for l in lam[1:]), lam[0] * lam[0]) - 1]
        if implied: eq += [lam[a] * lam[b] for a in range(M) for b in range(a + 1, M)]
        return eq, ine

    def dyn(x, u, xn):
        Nn = mg - u[2] - u[5]
        rows = [Nn * (xn[2] - h), Nn * (xn[0] - x[0]), Nn * (xn[1] - x[1])]
        # torque balance about the cube centre: r_L x f_L + r_R x f_R + tau = 0
        tq = [u[24], u[25], u[26]]
        for i in range(2):
            p = pads(xn)[i]; r = [p[a] - xn[a] for a in range(3)]; f = u[3 * i: 3 * i + 3]
            cr = [r[1] * f[2] - r[2] * f[1], r[2] * f[0] - r[0] * f[2], r[0] * f[1] - r[1] * f[0]]
            tq = [tq[a] + cr[a] for a in range(3)]
        return rows + tq

    def seq(xn): return []

    def sin_(xn):
        dx, dy = xn[3] - xn[5], xn[4] - xn[6]; o2 = dx * dx + dy * dy
        out = [xn[2] - h, 0.3 - xn[2], xn[7] - ZW_MIN, 0.35 - xn[7]]
        out += [1 - _sq(xn[i] * (1 / 0.3)) for i in (0, 1)] + [1 - _sq(xn[i] * (1 / 0.35)) for i in (3, 4, 5, 6)]
        out += [o2 - (2 * R_PAD) ** 2, (2 * R_PAD + 2 * STROKE) ** 2 - o2]
        return out

    def uin(u):
        return [1 - _sq(u[i] * (1 / fmax)) for i in range(6)]

    def stage_eq(x, u, xn):
        e0, _ = pad_rows(0, x, u, xn); e1, _ = pad_rows(1, x, u, xn)
        return e0 + e1

    def stage_ineq(x, u, xn):
        _, i0 = pad_rows(0, x, u, xn); _, i1 = pad_rows(1, x, u, xn)
        Nn = mg - u[2] - u[5]; Tx = -(u[0] + u[3]); Ty = -(u[1] + u[4])
        tab = [Nn, MU_TABLE * Nn - Tx, MU_TABLE * Nn + Tx, MU_TABLE * Nn - Ty, MU_TABLE * Nn + Ty]
        tab += [tau_k * Nn - u[24 + a] for a in range(3)] + [tau_k * Nn + u[24 + a] for a in range(3)]
        mv = [1 - _sq((xn[i] - x[i]) * (1 / dmax)) for i in range(8)]
        return i0 + i1 + tab + mv

    def cost(x, u, xn, k):
        w = wq * (1 + (40. if k == N - 1 else 0.))
        c = w * 100 * (_sq(xn[0]) + _sq(xn[1]) + _sq(xn[2] - zg))
        dx, dy = xn[3] - xn[5], xn[4] - xn[6]
        return c + wq * (1e-2 * _sq(xn[7] - 0.15) + 5e-2 * _sq(dx * dx + dy * dy - (2 * 0.04 + 2 * R_PAD) ** 2) * 100)

    ex, ey = np.array([np.cos(psi0), np.sin(psi0)]), np.array([-np.sin(psi0), np.cos(psi0)])
    pL0 = np.array([wx0, wy0]) + (0.04 + R_PAD) * ey; pR0 = np.array([wx0, wy0]) - (0.04 + R_PAD) * ey
    x0 = np.array([0., 0., h, pL0[0], pL0[1], pR0[0], pR0[1], 0.15])
    xscale = np.array([0.3, 0.3, 0.3, 0.35, 0.35, 0.35, 0.35, 0.35]); uscale = np.r_[[fmax] * 6, [1.] * 18, [0.05] * 3]
    o = StromOCP(name, nx, nu, N, xscale, uscale, dyn, seq, sin_, uin, x0, np.zeros(nx), 1.,
                 dict(dt=T / N, zg=zg, mu=mu, mg=mg, Hc=Hc, margin=margin, pad_dz=pad_dz, wx0=wx0, wy0=wy0, psi0=psi0,
                      groups=[('L', list(range(6, 15))), ('R', list(range(15, 24)))], modes=GRIP3D_MODES,
                      knot_sets=grip3d_knot_sets(pad_dz=pad_dz),
                      pad_points=lambda x: [(x[3] - x[0], x[4] - x[1], x[7] - PAD_D - x[2]), (x[5] - x[0], x[6] - x[1], x[7] - PAD_D - x[2])]),
                 stage_eq=stage_eq, stage_ineq=stage_ineq, cost=cost)
    o.meta['witness'] = lambda: grip3d_witness(o)
    return o


def grip3d_witness(o, face='y'):
    """Rotate / move the jaws over the cube (axis along the cube's y faces), descend, close, squeeze-lift, hold."""
    N = o.N; m = o.meta; h = H_CUBE; Hc = m['Hc']; mg = m['mg']; mu = m['mu']; dmax = 0.03
    X = np.zeros((N + 1, 8)); X[0] = o.x0; U = np.zeros((N, 27))
    zgrip = h + PAD_D - 0.01                       # low sphere 1 cm below the centre: both spheres on the face
    op = 0.006; tL = np.array([0., Hc + op]); tR = np.array([0., -Hc - op])
    st = X[0].copy(); seq = []
    # phase 1: move at height until both pads are within dmax of the targets per step
    nmove = int(np.ceil(max(np.abs(np.r_[tL - st[3:5], tR - st[5:7]]).max() / dmax, 1)))
    for a in np.linspace(0, 1, nmove + 1)[1:]:
        seq.append(([0, 0, h, *(st[3:5] + a * (tL - st[3:5])), *(st[5:7] + a * (tR - st[5:7])), 0.15], (8, 8), 0))
    nd = int(np.ceil((0.15 - zgrip) / dmax))
    for a in np.linspace(0, 1, nd + 1)[1:]:
        seq.append(([0, 0, h, *tL, *tR, 0.15 + a * (zgrip - 0.15)], (6, 7), 0))
    seq.append(([0, 0, h, 0, Hc, 0, -Hc, zgrip], (6, 7), 0))
    nl = N - len(seq); assert nl >= 3, ('horizon too short for the witness', N, len(seq))
    dz = (m['zg'] - h) / nl; assert dz <= dmax
    fn = mg / 2 / mu * 1.5
    for k in range(nl):
        seq.append(([0, 0, h + (k + 1) * dz, 0, Hc, 0, -Hc, zgrip + (k + 1) * dz], (2, 3), 1))
    for k, (xn, (mL, mR), sq) in enumerate(seq):
        X[k + 1] = xn; U[k, 6 + mL] = 1; U[k, 15 + mR] = 1
        if sq:
            U[k, :6] = [0, -fn, mg / 2, 0, fn, mg / 2]
            p = o.meta  # torque: pads symmetric about the centre -> zero
    return X, U


# ------------------------------------------------------------------------------------------------- M4p pinch_allegro
ALG = dict(boxF=(-0.025, 0.075, -0.095, -0.045), boxT=(-0.070, -0.015, -0.095, -0.035), r_tip=0.012, r_bar=0.015,
           bar_z=0.016, mass=0.1, mu=1.0, mu_table=0.6, wz_floor=0.03, tipF0=(0.065, -0.100), tipT0=(-0.045, -0.100))


ALG_OBJ = dict(bar=dict(r_bar=0.015, bar_z=0.016, mass=0.1, support='slide'),
               sdriver=dict(r_bar=0.013, bar_z=0.02, mass=0.05, support='roll'))   # screwdriver: on two spheres centred on its axis


def pinch_allegro(N=15, wy0=-0.06, wz0=0.22, lift=0.08, margin=0.3, dmax=0.03, fmax=3.0, T=3.0, hs=0.008, implied=True,
                  name='pinch_allegro', obj='bar', dtip=0.0):
    """M4p: the Allegro pinch of the bar in the plane across the bar (y = across, z = up; bar centre starts at y = 0).
    x = (cy, cz, yF, zF, yT, zT, yw, zw): bar centre; finger-group tip (ff / mf / rf share (y, z), spread along the bar);
        thumb tip; wrist. Tips inside their reach boxes relative to the wrist (allegro_reach.py, IK on a grid).
    u = (fFy, fFz, fTy, fTz, lamF[6], lamT[6]): as M1a (finger group = left pad on the bar's +y side, thumb = right pad).
    Bar cross-section: the round bar inflated by the fingertip radius, as a square of half-width Hc = r_bar + r_tip; side
    contact only within |z| <= hs of the bar's mid-height (normal within ~17 deg of horizontal), top contact |y| <= hs."""
    A = dict(ALG, **ALG_OBJ[obj]); h = A['r_bar']; Hc = h + A['r_tip']; mu = A['mu'] / (1 + margin); mg = A['mass'] * G
    z0 = A['bar_z']; zg = z0 + lift; wq = 50.0 / N
    faces = [((1., 0.), (0., 1.)), ((-1., 0.), (0., 1.)), ((0., 1.), (1., 0.))]
    bF, bT = A['boxF'], A['boxT']

    def pad_rows(i, x, u, xn):
        c0, c1 = (x[0], x[1]), (xn[0], xn[1])
        p0 = (x[2 + 2 * i], x[3 + 2 * i]); p1 = (xn[2 + 2 * i], xn[3 + 2 * i])
        r0 = (p0[0] - c0[0], p0[1] - c0[1]); r1 = (p1[0] - c1[0], p1[1] - c1[1])
        fy, fz = u[2 * i], u[2 * i + 1]; lam = u[4 + 6 * i: 10 + 6 * i]
        eq, ine = [], []
        for j, (n, t) in enumerate(faces):
            g0 = n[0] * r0[0] + n[1] * r0[1] - Hc; g1 = n[0] * r1[0] + n[1] * r1[1] - Hc
            t0 = t[0] * r0[0] + t[1] * r0[1]; t1 = t[0] * r1[0] + t[1] * r1[1]
            fn = -(n[0] * fy + n[1] * fz); ft = t[0] * fy + t[1] * fz; L = lam[j]
            eq += [L * g0, L * g1, L * (t1 - t0)]
            ine += [L * (hs - t0), L * (hs + t0), L * (hs - t1), L * (hs + t1), L * (mu * fn - ft), L * (mu * fn + ft)]
            Lf = lam[3 + j]; ine += [Lf * g0, Lf * g1]
        sf = lam[3] + lam[4] + lam[5]
        eq += [sf * fy, sf * fz]
        eq += [l * (1 - l) for l in lam] + [sum((l * l for l in lam[1:]), lam[0] * lam[0]) - 1]
        if implied: eq += [lam[a] * lam[b] for a in range(6) for b in range(a + 1, 6)]
        return eq, ine

    roll = A.get('support') == 'roll'

    def dyn(x, u, xn):
        Nn = mg - u[1] - u[3]
        if not roll:
            return [Nn * (xn[1] - z0), Nn * (xn[0] - x[0])]
        # rolling support (D-sl): no sideways friction (T = 0 via mu_table 0 below), the object may roll; torque about the
        # axis must balance (the spheres on the axis give none): r_F x f_F + r_T x f_T = 0
        tq = 0
        for i in range(2):
            ry, rz = xn[2 + 2 * i] - xn[0], xn[3 + 2 * i] - xn[1]
            tq = tq + ry * u[2 * i + 1] - rz * u[2 * i]
        return [Nn * (xn[1] - z0), tq]

    def seq(xn): return []

    def sin_(xn):
        cy, cz, yF, zF, yT, zT, yw, zw = xn
        out = [cz - z0, 0.3 - cz, 1 - _sq(cy * (1 / 0.3)), zw - A['wz_floor'], 0.4 - zw, zF - A['r_tip'], zT - A['r_tip']]
        out += [(yF - yw) - bF[0], bF[1] - (yF - yw), (zF - zw) - bF[2], bF[3] - (zF - zw)]
        out += [(yT - yw) - bT[0], bT[1] - (yT - yw), (zT - zw) - bT[2], bT[3] - (zT - zw)]
        out += [1 - _sq(v * (1 / 0.35)) for v in (yF, yT, yw)]
        return out

    def uin(u): return [1 - _sq(u[i] * (1 / fmax)) for i in range(4)]

    def stage_eq(x, u, xn):
        e0, _ = pad_rows(0, x, u, xn); e1, _ = pad_rows(1, x, u, xn)
        return e0 + e1

    def stage_ineq(x, u, xn):
        _, i0 = pad_rows(0, x, u, xn); _, i1 = pad_rows(1, x, u, xn)
        Nn = mg - u[1] - u[3]; Tt = -(u[0] + u[2])
        mv = [1 - _sq((xn[i] - x[i]) * (1 / dmax)) for i in range(8)]
        if dtip > 0:   # D-speed per actuator group: fingertip motion relative to the wrist (weak finger servos, kp 3)
            for i in range(2):
                for c in range(2):
                    d = (xn[2 + 2 * i + c] - xn[6 + c]) - (x[2 + 2 * i + c] - x[6 + c])
                    mv.append(1 - _sq(d * (1 / dtip)))
        mt = 0.0 if roll else A['mu_table']
        return i0 + i1 + [Nn, mt * Nn - Tt, mt * Nn + Tt] + mv

    def cost(x, u, xn, k):
        w = wq * (1 + (40. if k == N - 1 else 0.))
        return w * 100 * (_sq(xn[0]) + _sq(xn[1] - zg)) + wq * 1e-2 * _sq(xn[7] - wz0)

    tF0, tT0 = A['tipF0'], A['tipT0']
    x0 = np.array([0., z0, wy0 + tF0[0], wz0 + tF0[1], wy0 + tT0[0], wz0 + tT0[1], wy0, wz0])
    xscale = np.array([0.3, 0.3, 0.35, 0.35, 0.35, 0.35, 0.35, 0.4]); uscale = np.r_[[fmax] * 4, [1.] * 12]
    o = StromOCP(name, 8, 16, N, xscale, uscale, dyn, seq, sin_, uin, x0, np.zeros(8), 1.,
                 dict(dt=T / N, zg=zg, z0=z0, obj=obj, dtip=dtip, mu=mu, mg=mg, Hc=Hc, margin=margin, wy0=wy0, wz0=wz0, hs=hs,
                      groups=[('F', list(range(4, 10))), ('T', list(range(10, 16)))], modes=['c+y', 'c-y', 'ctop', 'f+y', 'f-y', 'ftop'],
                      knot_sets=pinch_knot_sets(Hc=Hc, h=hs),
                      pad_points=lambda x: [(x[2] - x[0], x[3] - x[1]), (x[4] - x[0], x[5] - x[1])]),
                 stage_eq=stage_eq, stage_ineq=stage_ineq, cost=cost)
    o.meta['witness'] = lambda: pinch_allegro_witness(o)
    return o


def pinch_allegro_witness(o, dmax=0.03):
    """Wrist over the bar with the tips straddling it, descend, close, squeeze-lift, hold (constant tip offsets per phase)."""
    N = o.N; m = o.meta; Hc = m['Hc']; z0 = m['z0']; mg = m['mg']; mu = m['mu']
    X = [o.x0.copy()]; modes = []; forces = []
    dtip = m.get('dtip', 0.0)
    def rel(v): v = np.asarray(v); return np.r_[v[2:4] - v[6:8], v[4:6] - v[6:8]]
    def go(target, mode, f=None, steps=None):
        cur = X[-1]; n = steps or max(1, int(np.ceil(np.abs(np.asarray(target) - cur).max() / dmax - 1e-9)))
        if dtip > 0: n = max(n, int(np.ceil(np.abs(rel(target) - rel(cur)).max() / dtip - 1e-9)))
        for a in np.linspace(0, 1, n + 1)[1:]:
            X.append(cur + a * (np.asarray(target) - cur)); modes.append(mode); forces.append(f)
    op = 0.006; relF, relT = 0.016, -0.050; tz = -0.070                       # tip offsets from the wrist (inside the boxes)
    yw = Hc + op - relF                                                        # wrist y with the tips straddling the bar
    go([0, z0, yw + relF, 0.22 + tz, yw + relT, 0.22 + tz, yw, 0.22], (5, 5))
    zwg = z0 - tz
    go([0, z0, yw + relF, zwg + tz, yw + relT, zwg + tz, yw, zwg], (3, 4))
    go([0, z0, Hc, zwg + tz, -Hc, zwg + tz, yw, zwg], (3, 4))
    nl = N - len(modes); assert nl >= 3, len(modes)
    nl = max(nl, int(np.ceil((o.meta['zg'] - z0) / dmax)))
    fn = mg / 2 / mu * 1.5
    go([0, z0 + (o.meta['zg'] - z0), Hc, zwg + tz + (o.meta['zg'] - z0), -Hc, zwg + tz + (o.meta['zg'] - z0), yw, zwg + (o.meta['zg'] - z0)],
       (0, 1), f=[-fn, mg / 2, fn, mg / 2], steps=nl)
    X = np.array(X[:N + 1]); U = np.zeros((N, 16))
    for k in range(N):
        U[k, 4 + modes[k][0]] = 1; U[k, 10 + modes[k][1]] = 1
        if forces[k] is not None: U[k, :4] = forces[k]
    return X, U


def pinch_lift_witness(o):
    """Hand-written lift: open + move over the cube, descend, close (contact), lift with a squeeze, hold."""
    N = o.N; m = o.meta; h = H_CUBE; Hc = m['Hc']; cy0 = m['cy0']; mg = m['mg']; mu = m['mu']
    X = np.zeros((N + 1, 5)); X[0] = o.x0; U = np.zeros((N, 16))
    zgrip = h + PAD_D                    # pad point at the cube centre height
    open_ = 0.006
    tgt = [cy0 + Hc + open_, cy0 - Hc - open_]
    sched = []                            # per step: target (cy, cz, yL, yR, zw), modes (L, R), squeeze
    st = X[0].copy()
    # 1) move pads over the cube at height (3 steps), 2) descend (2 steps), 3) close (1 step), 4) lift (rest)
    nl = N - 6; dz = (m['zg'] - h) / nl
    plan = []
    for a in (1 / 3, 2 / 3, 1.0): plan.append(([cy0, h, st[2] + a * (tgt[0] - st[2]), st[3] + a * (tgt[1] - st[3]), 0.15], (5, 5), 0))
    for a in (0.5, 1.0): plan.append(([cy0, h, tgt[0], tgt[1], 0.15 + a * (zgrip - 0.15)], (3, 4), 0))
    plan.append(([cy0, h, cy0 + Hc, cy0 - Hc, zgrip], (3, 4), 0))
    for k in range(nl): plan.append(([cy0, h + (k + 1) * dz, cy0 + Hc, cy0 - Hc, zgrip + (k + 1) * dz], (0, 1), 1))
    fn = mg / 2 / mu * 1.5
    for k, (xn, (mL, mR), sq) in enumerate(plan[:N]):
        X[k + 1] = xn
        U[k, 4 + mL] = 1; U[k, 10 + mR] = 1
        if sq: U[k, :4] = [-fn, mg / 2, fn, mg / 2]
    return X, U


def check_model(o, X, U, tol=1e-7):
    sys.path.insert(0, TAP)
    import incumbent as INC
    rep = INC.generic_report(o, X, U, tol=tol)
    return rep, INC.cost(o, X, U)


def push_bot_kap(N=30, kap=0.0, **kw):
    """E0-k: SPOT push_bot with the soft-wall complementarity rows l_i (l_i/k_i + gap_i) = kap * lam_max (kap in scaled
    units: lam / lam_max times the gap). kap = 0 is the original model. The name stays 'push_bot' so contact_modes.py
    rounds the moments into the ORIGINAL (kap = 0) model."""
    from dataclasses import replace
    from tap_sos_jax.spot_models import push_bot
    o = push_bot(N=N, **kw); dyn = o.dynamics; c = F(kap) * 100.0
    def d2(x, u, xn):
        d = list(dyn(x, u, xn)); d[2] = d[2] - c; d[3] = d[3] - c; return d
    return replace(o, dynamics=d2)


MODELS = dict(pinch_lift=pinch_lift, pinch_tilt=pinch_tilt, grip3d=grip3d, pinch_allegro=pinch_allegro, push_bot_kap=push_bot_kap)


def make(name, N=15, seed=-1, **kw):
    """seed >= 0: random lateral cube offset matching GripperCubeLift (cube y 0.08 +- 0.03 from the wrist axis)."""
    if seed >= 0 and name == 'push_bot_kap':
        from tap_sos_jax.spot_models import random_push_bot_x0
        kw.update(random_push_bot_x0(np.random.default_rng(seed)))
    if seed >= 0 and name == 'pinch_allegro':   # AllegroBBarLift (7300) / AllegroScrewdriver (7200) seed: wrist start across the object
        rng = np.random.default_rng((7200 if kw.get('obj') == 'sdriver' else 7300) + seed)
        bxy = np.array([0.06, 0.0]) + rng.uniform(-0.02, 0.02, 2); yaw = rng.uniform(-0.3, 0.3)
        ex = np.array([np.cos(yaw), np.sin(yaw)])                 # across the bar (bar axis = bar-frame y)
        kw.setdefault('wy0', float((np.array([0.0, -0.05]) - bxy) @ ex))
    if seed >= 0 and name == 'grip3d':   # GripperCubeLift seed: wrist start and jaw yaw relative to the cube (cube frame)
        aligned = kw.pop('aligned', False)
        rng = np.random.default_rng(5000 + seed)
        ax = 0.10 + rng.uniform(-0.03, 0.03); ay = 0.08 + rng.uniform(-0.03, 0.03)
        rng.uniform(-0.03, 0.03); rng.uniform(-0.03, 0.03); ya = 0.0 if aligned else rng.uniform(-0.5, 0.5, 2)[0]
        c, s_ = np.cos(ya), np.sin(ya); d = np.array([-ax, -ay])           # wrist start - cube (world)
        kw.setdefault('wx0', c * d[0] + s_ * d[1]); kw.setdefault('wy0', -s_ * d[0] + c * d[1]); kw.setdefault('psi0', -ya)
    if seed >= 0 and name.startswith('pinch'):
        yawtask = kw.pop('yaw', False)
        rng = np.random.default_rng(5000 + seed)
        ax = 0.10 + rng.uniform(-0.03, 0.03); ay = 0.08 + rng.uniform(-0.03, 0.03)
        if not yawtask:                   # GripperCubeLiftAligned: pinch plane = world y-z through the cube
            kw.setdefault('wy0', -ay)
        else:                             # GripperCubeLift: pinch plane along the cube's own y axis (cube yaw in [-0.5, 0.5])
            rng.uniform(-0.03, 0.03); rng.uniform(-0.03, 0.03); ya = rng.uniform(-0.5, 0.5, 2)[0]
            kw.setdefault('wy0', ax * np.sin(ya) - ay * np.cos(ya))   # (wrist start - cube) . e_y(cube)
    return MODELS[name](N=N, **kw)


if __name__ == '__main__':
    for N in (10, 15, 25):
        o = make('pinch_lift', N)
        X, U = o.meta['witness']()
        rep, c = check_model(o, X, U)
        print(N, rep, 'cost', round(c, 4))

try:   # E1 hook (2026-12-01): A-T push-T models live in pop_models_pusht.py; make() dispatches their names with the seed
    import pop_models_pusht as _PT; _PT.register(sys.modules[__name__])
except ImportError: pass
