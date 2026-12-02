"""S1: the abstract model of abstract.AbstractModel.solve, written for batched ALPAS (tap_sos_jax.alpas_fast) in JAX.

Same variables, constraints, cost and settings as abstract.py (all constants imported from there); built from an
AbstractModel instance (its geometry: obj_geoms, env, sup, reach, rigid, rad, body_pts, B0p/B0R, c0).

OCP layout (stage t = knot k-1 -> knot k, k = 1..N; knot 0 fixed as in abstract.py):
  state  x_k = [BP, BR, OP, OR, C_1..C_S (base frame) | BP, BR, C of knot k-1]   (the copy carries the smoothness term)
  input  u_t = [F_1..F_S, FS_1..FS_ns] / mg      (forces of knot k; unscheduled ones pinned to 0 by equality rows)
  rows   every abstract.py row of knot k, multiplied by the schedule mask of its stage (masked rows are 0 <= 0 / 0 = 0,
         absorbed by the augmented Lagrangian); physical units as in abstract.py, except force rows divided by mg.
Everything numeric is a per-problem parameter (geometry, schedule tables, goal), so one compiled solver serves every
problem with the same structure (slot / support / geom counts and geom types, N): all candidates of a seed and all seeds
of a task.
"""
import os, sys, dataclasses, time
import numpy as np
from scipy.spatial.transform import Rotation
HERE = os.path.dirname(os.path.abspath(__file__)); TAP = '/storage/ice1/5/3/gchou3/tap_sos_jax_paper'
if TAP not in sys.path: sys.path.insert(0, TAP)
if HERE not in sys.path: sys.path.insert(0, HERE)
os.environ.setdefault('XLA_PYTHON_CLIENT_PREALLOCATE', 'false')   # float64 only inside alpas_screen (jax.enable_x64 context)
import abstract as AB

GS, GC, GY, GB, GP = (int(AB.G.mjGEOM_SPHERE), int(AB.G.mjGEOM_CAPSULE), int(AB.G.mjGEOM_CYLINDER), int(AB.G.mjGEOM_BOX),
                      int(AB.G.mjGEOM_PLANE))


# ------------------------------------------------------------------------------------------------ jax geometry helpers
def _jp():
    import jax.numpy as jp
    return jp


def rod(r):
    jp = _jp(); th = jp.sqrt(jp.sum(r * r) + 1e-12); k = r / th
    K = jp.array([[0., -k[2], k[1]], [k[2], 0., -k[0]], [-k[1], k[0], 0.]])
    return jp.eye(3) + jp.sin(th) * K + (1 - jp.cos(th)) * (K @ K)


def tangents(n):
    jp = _jp(); a = jp.where(jp.abs(n[0]) < 0.9, jp.array([1., 0, 0]), jp.array([0., 1, 0]))
    t1 = jp.cross(n, a); t1 = t1 / jp.sqrt(jp.sum(t1 * t1) + 1e-12); return t1, jp.cross(n, t1)


def sdf_local(t, s, q):
    """analytic signed distance of a primitive (type t static, size s) at local point q; as abstract._sdf_local."""
    jp = _jp(); nrm = lambda v: jp.sqrt(jp.sum(v * v) + 1e-30)
    if t == GS: return nrm(q) - s[0]
    if t == GC:
        z = jp.clip(q[2], -s[1], s[1]); return nrm(q - jp.array([0., 0., 1.]) * z) - s[0]
    if t == GY:
        dr = jp.sqrt(q[0] ** 2 + q[1] ** 2 + 1e-12) - s[0]; dz = jp.abs(q[2]) - s[1]
        return jp.sqrt(jp.maximum(dr, 0) ** 2 + jp.maximum(dz, 0) ** 2 + 1e-12) + jp.minimum(jp.maximum(dr, dz), 0)
    if t == GB:
        e = jp.abs(q) - s[:3]; return jp.sqrt(jp.sum(jp.maximum(e, 0) ** 2) + 1e-12) + jp.minimum(jp.max(e), 0)
    if t == GP: return q[2]
    raise ValueError(f'geom type {t} has no analytic sdf here')


class AbstractJax:
    """built from an AbstractModel AM for horizon N; problem parameters from params(...)."""

    def __init__(self, AM, N):
        self.AM = AM; self.N = N; self.Sn = len(AM.slots); self.ns = len(AM.sup)
        self.ot = tuple(t for t, _, _, _ in AM.obj_geoms); self.et = tuple(t for t, _, _, _ in AM.env)
        self.rig = tuple((a, b) for a, b, _ in AM.rigid)
        self.nbp = sum(len(p) for p, _ in AM.body_pts)
        Sn = self.Sn; self.nq = 12 + 3 * Sn; self.nx = self.nq + 6 + 3 * Sn; self.nu = 3 * Sn + 3 * self.ns
        self.key = (N, Sn, self.ns, self.ot, self.et, self.rig, self.nbp, AB.SWEPT)

    def _rb(self, g):   # bounding radius of a slot (abstract.py ABS_RBOUND); = core radius when absent
        return float(getattr(self.AM, 'rbound', self.AM.rad).get(g, self.AM.rad[g]))

    # -------------------------------------------------------------------------------------------- parameters
    def geom_params(self, T):
        AM = self.AM; o = AM.o; m = AM.m; S_ = AM.S
        mg = 9.81 * o['mass']; mu = min(float(m.geom_friction[g][0]) for g in o['geoms']) / (1 + AB.MARGIN)
        R0o = Rotation.from_quat(np.roll(o['start'][3:], -1)).as_matrix()
        Qd = np.diag(np.asarray(S_.task.Q)) if np.ndim(S_.task.Q) == 2 else np.asarray(S_.task.Q); qa = o['qadr']
        r_goal = (Rotation.from_quat(np.roll(o['goal'][3:], -1)) * Rotation.from_matrix(R0o).inv()).as_rotvec()
        w_rot = AB.W_GOAL * 0.01 if Qd[qa + 3:qa + 7].max() > 0 else 0.0
        f = lambda L, i: np.array([np.asarray(x[i], float) for x in L]) if L else np.zeros((0, 3))
        bp = [p_ for pts_b, _ in AM.body_pts for p_ in pts_b]; brad = [rb for pts_b, rb in AM.body_pts for _ in pts_b]
        return dict(h=T / self.N, mg=mg, mu=mu, B0R=AM.B0R, R0o=R0o, com=np.asarray(o['com'], float), goal=np.asarray(o['goal'][:3], float),
                    r_goal=r_goal, w_rot=w_rot, bp_lo=AM.bp_lo, bp_hi=AM.bp_hi, br_lo=AM.br_lo, br_hi=AM.br_hi,
                    rmu=np.array([AM.reach[g][0] for g in AM.slots]), rU=np.array([AM.reach[g][1] for g in AM.slots]),
                    rlo=np.array([AM.reach[g][2] for g in AM.slots]), rhi=np.array([AM.reach[g][3] for g in AM.slots]),
                    rad=np.array([AM.rad[g] for g in AM.slots], float), rclr=np.array([max(AM.rad[g] + AB.CLEAR, self._rb(g)) for g in AM.slots], float), rigv=np.array([v for _, _, v in AM.rigid]).reshape(-1, 3),
                    og_s=np.array([np.resize(np.asarray(s, float), 3) for _, s, _, _ in AM.obj_geoms]), og_p=f(AM.obj_geoms, 2), og_R=np.array([x[3] for x in AM.obj_geoms]),
                    eg_s=np.array([np.resize(np.asarray(s, float), 3) for _, s, _, _ in AM.env]).reshape(-1, 3), eg_p=f(AM.env, 2),
                    eg_R=np.array([x[3] for x in AM.env]).reshape(-1, 3, 3),
                    sp=np.array([sp['p'] for sp in AM.sup]).reshape(-1, 3), mus=np.array([sp['mu'] / (1 + AB.MARGIN) for sp in AM.sup]),
                    bpts=np.array(bp).reshape(-1, 3), brad=np.array(brad, float))

    def sched_params(self, on, env):
        N, Sn = on.shape; on = np.asarray(on, bool); eon = np.asarray(env['on'], bool); esl = np.asarray(env['slide'], bool)
        prev_on = np.vstack([np.zeros((1, Sn), bool), on[:-1]]); prev_eon = np.vstack([np.zeros((1, self.ns), bool), eon[:-1]])
        kk = np.arange(N)[:, None]
        cstick = on & prev_on & (kk >= 1)
        swept = ~(on & (kk >= 1) & prev_on) if AB.SWEPT else np.zeros_like(on)
        rad = np.array([self.AM.rad[g] for g in self.AM.slots]); rb = np.array([self._rb(g) for g in self.AM.slots])
        swr = np.where(~on & ~((kk >= 1) & prev_on), rb[None], rad[None])   # free segments: whole slot clear (abstract.py rbound)
        econt = eon & ~((kk >= 1) & ~prev_eon)           # continuity row exists (abstract.py: skip when making contact)
        return dict(on=on.astype(float), eon=eon.astype(float), eslc=(econt & esl).astype(float), estc=(econt & ~esl).astype(float),
                    cstick=cstick.astype(float), swept=swept.astype(float), swr=swr.astype(float), kge2=(np.arange(N) >= 1).astype(float))

    # -------------------------------------------------------------------------------------------- model rows
    def _unpack(self, x):
        Sn = self.Sn; nq = self.nq
        return dict(BP=x[0:3], BR=x[3:6], OP=x[6:9], OR=x[9:12], C=x[12:nq].reshape(Sn, 3),
                    pBP=x[nq:nq + 3], pBR=x[nq + 3:nq + 6], pC=x[nq + 6:].reshape(Sn, 3))

    def sdf_obj(self, pw, P, R, p):
        jp = _jp(); q = R.T @ (pw - P); out = None
        for j, t in enumerate(self.ot):
            v = sdf_local(t, p['og_s'][j], p['og_R'][j].T @ (q - p['og_p'][j]))
            out = v if out is None else jp.minimum(out, v)
        return out

    def sdf_env(self, pw, p):
        jp = _jp(); out = None
        for j, t in enumerate(self.et):
            v = sdf_local(t, p['eg_s'][j], p['eg_R'][j].T @ (pw - p['eg_p'][j]))
            out = v if out is None else jp.minimum(out, v)
        return out

    def rows(self, x, u, y, c, p):
        """(eq rows, ineq rows <= 0) of stage c in abstract.py units (force rows / mg) + their group names (static)."""
        import jax
        jp = _jp(); Sn, ns = self.Sn, self.ns; X, Y = self._unpack(x), self._unpack(y)
        mg, mu, h = p['mg'], p['mu'], p['h']
        on, eon = p['on'][c], p['eon'][c]
        F = u[:3 * Sn].reshape(Sn, 3) * mg; FS = u[3 * Sn:].reshape(ns, 3) * mg
        E, I = [], []   # (name, array)
        e = lambda n, v: E.append((n, jp.atleast_1d(v)))
        i_ = lambda n, v: I.append((n, jp.atleast_1d(v)))
        # copy of the current knot (smoothness)
        e(None, y[self.nq:] - jp.concatenate([X['BP'], X['BR'], X['C'].ravel()]))
        R0o, B0R = p['R0o'], p['B0R']
        Rb = rod(Y['BR']) @ B0R; Ro = rod(Y['OR']) @ R0o
        Rbp = rod(X['BR']) @ B0R; Ro_prev = rod(X['OR']) @ R0o
        i_(None, jp.concatenate([p['bp_lo'] - Y['BP'], Y['BP'] - p['bp_hi'], p['br_lo'] - Y['BR'], Y['BR'] - p['br_hi']]))
        for s in range(Sn):
            v = p['rU'][s] @ (Y['C'][s] - p['rmu'][s]); i_('reach', jp.concatenate([p['rlo'][s] - v, v - p['rhi'][s]]))
        for j, (a, b) in enumerate(self.rig): e('rigid', Y['C'][a] - Y['C'][b] - p['rigv'][j])
        ftot = jp.array([0., 0., -mg]); tq = jp.zeros(3); cw = Y['OP'] + Ro @ p['com']
        gso = jax.grad(self.sdf_obj)
        for s in range(Sn):
            r = p['rad'][s]; pw = Y['BP'] + Rb @ Y['C'][s]
            i_('slot-env', r - self.sdf_env(pw, p))
            d_ = self.sdf_obj(pw, Y['OP'], Ro, p); gd = gso(pw, Y['OP'], Ro, p)
            n = gd / jp.sqrt(jp.sum(gd * gd) + 1e-12); f = F[s]; fn = -jp.dot(f, n); t1, t2 = tangents(n)
            e('contact', on[s] * (d_ - r))
            i_('fn_min', on[s] * (AB.FN_MIN * mg - fn) / mg)
            i_(None, on[s] * jp.array([jp.dot(f, t1) - mu * fn, -jp.dot(f, t1) - mu * fn, jp.dot(f, t2) - mu * fn, -jp.dot(f, t2) - mu * fn]) / mg)
            e(None, (1 - on[s]) * u[3 * s:3 * s + 3])
            ftot = ftot + on[s] * f; tq = tq + on[s] * jp.cross(pw - r * n - cw, f)
            i_('clear', (1 - on[s]) * (p['rclr'][s] - d_))
            if AB.SWEPT:
                pw0 = X['BP'] + Rbp @ X['C'][s]
                i_('swept', p['swept'][c][s] * jp.stack([p['swr'][c][s] - self.sdf_obj((1 - w) * pw0 + w * pw, (1 - w) * X['OP'] + w * Y['OP'], Ro, p) for w in (0.25, 0.5, 0.75)]))
        if self.nbp:
            i_('body clear', jp.stack([p['brad'][j] - self.sdf_obj(Y['BP'] + Rb @ p['bpts'][j], Y['OP'], Ro, p) for j in range(self.nbp)]))
        gse = jax.grad(self.sdf_env)
        for s in range(ns):
            spp = p['sp'][s]; pw = Y['OP'] + Ro @ spp; gap = self.sdf_env(pw, p); ge = gse(pw, p); ne = ge / jp.sqrt(jp.sum(ge * ge) + 1e-12)
            fs = FS[s]; fn = jp.dot(fs, ne); mus = p['mus'][s]; u1, u2 = tangents(ne)
            i_('env clear', (1 - eon[s]) * (-gap))
            e('env contact', eon[s] * gap)
            i_(None, eon[s] * jp.array([-fn, jp.dot(fs, u1) - mus * fn, -jp.dot(fs, u1) - mus * fn, jp.dot(fs, u2) - mus * fn, -jp.dot(fs, u2) - mus * fn]) / mg)
            e(None, (1 - eon[s]) * u[3 * Sn + 3 * s:3 * Sn + 3 * s + 3])
            ftot = ftot + eon[s] * fs; tq = tq + eon[s] * jp.cross(pw - cw, fs)
            d_sp = (Y['OP'] + Ro @ spp) - (X['OP'] + Ro_prev @ spp)
            i_('env slide', p['eslc'][c][s] * jp.dot(fs, d_sp) / mg)
            i_('env stick', p['estc'][c][s] * jp.concatenate([-AB.STICK - d_sp, d_sp - AB.STICK]))
        dO = Y['OP'] - X['OP']; dR = Y['OR'] - X['OR']
        i_('speed obj', jp.concatenate([-AB.V_OBJ * h - dO, dO - AB.V_OBJ * h])); i_('speed obj rot', jp.concatenate([-AB.W_OBJ * h - dR, dR - AB.W_OBJ * h]))
        for s in range(Sn):
            pw = Y['BP'] + Rb @ Y['C'][s]; pw0 = X['BP'] + Rbp @ X['C'][s]
            dq = Ro.T @ (pw - Y['OP']) - Ro_prev.T @ (pw0 - X['OP'])
            i_('contact stick', p['cstick'][c][s] * jp.concatenate([-AB.STICK - dq, dq - AB.STICK]))
        e('balance F', ftot / mg); e('balance T', tq / (mg * 0.05))
        dB = Y['BP'] - X['BP']; dBR = Y['BR'] - X['BR']
        i_('speed base', jp.concatenate([-AB.V_BASE * h - dB, dB - AB.V_BASE * h])); i_('speed base rot', jp.concatenate([-AB.V_BROT * h - dBR, dBR - AB.V_BROT * h]))
        dC = (Y['C'] - X['C']).ravel(); i_(None, jp.concatenate([-AB.V_SLOT * h - dC, dC - AB.V_SLOT * h]))
        return E, I

    def groups(self, p_example):
        import jax
        E, I = self.rows(np.zeros(self.nx), np.zeros(self.nu), np.zeros(self.nx), 0, jax.tree.map(np.asarray, p_example))
        ge = sum([[n] * int(np.size(v)) for n, v in E], []); gi = sum([[n] * int(np.size(v)) for n, v in I], [])
        return ge, gi

    def g(self, x, u, y, c, p):
        jp = _jp(); E, _ = self.rows(x, u, y, c, p); return jp.concatenate([v for _, v in E])

    def h(self, x, u, y, c, p):
        jp = _jp(); _, I = self.rows(x, u, y, c, p); return jp.concatenate([v for _, v in I])

    def l(self, x, u, y, c, p):
        jp = _jp(); Sn = self.Sn; X, Y = self._unpack(x), self._unpack(y)
        Fs = u[:3 * Sn].reshape(Sn, 3)
        J = AB.W_F * jp.sum(p['on'][c][:, None] * Fs * Fs) + AB.W_BROT * jp.sum(Y['BR'] ** 2)
        sm = jp.sum((Y['BP'] - 2 * X['BP'] + X['pBP']) ** 2) + jp.sum((Y['BR'] - 2 * X['BR'] + X['pBR']) ** 2) + jp.sum((Y['C'] - 2 * X['C'] + X['pC']) ** 2)
        return J + p['kge2'][c] * AB.W_SMOOTH * sm

    def lf(self, x, p):
        jp = _jp(); X = self._unpack(x)
        return AB.W_GOAL * jp.sum((X['OP'] - p['goal']) ** 2) + p['w_rot'] * jp.sum((X['OR'] - p['r_goal']) ** 2) + 1e-3 * jp.sum(X['OR'] ** 2)

    # -------------------------------------------------------------------------------------------- initial guess (= AM.solve)
    def initial_guess(self, on, T, pts=None, nrm=None, env=None, grasp0=None, objp0=None, objR0=None):
        AM = self.AM; o = AM.o; N, Sn = on.shape; mg = 9.81 * o['mass']
        p_start = np.asarray(o['start'][:3], float); R0o = Rotation.from_quat(np.roll(o['start'][3:], -1)).as_matrix()
        eon = None if env is None else np.asarray(env['on'], bool)
        k1 = int(np.argmax(on.any(1))) + 1; kl = min(k1 + 2, N)
        if eon is not None and (~eon.any(1)).any(): kl = int(np.argmax(~eon.any(1))) + 1
        objp = [p_start + max(0.0, (k - kl) / max(N - kl, 1)) * (o['goal'][:3] - p_start) for k in range(N + 1)]
        if objp0 is not None: objp = [np.asarray(v, float) for v in objp0]
        Bg = None; g0c = None
        if grasp0 is not None:
            Rg = Rotation.from_rotvec(grasp0[1]).as_matrix() @ AM.B0R; Bg = (Rg, grasp0[0]); g0c = grasp0[2]
        elif pts is not None:
            con = [i for i in range(Sn) if on[:, i].any() and np.linalg.norm(nrm[i]) > 0]
            if len(con) >= 2:
                A_ = np.array([AM.reach[AM.slots[i]][0] for i in con]); W_ = np.array([R0o @ (pts[i] + AM.rad[AM.slots[i]] * nrm[i]) for i in con])
                ca_, cw_ = A_.mean(0), W_.mean(0); H = (A_ - ca_).T @ (W_ - cw_); U_, _, Vt = np.linalg.svd(H); Dg = np.diag([1, 1, np.sign(np.linalg.det(Vt.T @ U_.T))])
                Rg = Vt.T @ Dg @ U_.T; Bg = (Rg, cw_ - Rg @ ca_)
        BP = np.zeros((N + 1, 3)); BR = np.zeros((N + 1, 3)); OP = np.array(objp); OR = np.zeros((N + 1, 3)); C = np.zeros((N + 1, Sn, 3))
        for k in range(N + 1):
            if Bg is None:
                BP[k] = AM.B0p; C[k] = [AM.c0[g] for g in AM.slots]; continue
            a_ = min(1.0, k / max(k1, 1)); Rk = Rotation.from_matrix(AM.B0R).inv() * Rotation.from_matrix(Bg[0])
            Rbk = (Rotation.from_rotvec(a_ * Rk.as_rotvec()) * Rotation.from_matrix(AM.B0R)).as_matrix()
            tk_ = (1 - a_) * AM.B0p + a_ * (Bg[1] + (objp[k] - p_start))
            if objR0 is not None and k >= k1:   # abstract.py: the grasp turns rigidly with the object about its position
                Rrel = Rotation.from_matrix(np.asarray(objR0[k]) @ R0o.T); Rb_ = Rrel * Rotation.from_matrix(Bg[0])
                tk_ = objp[k] + Rrel.apply(Bg[1] - p_start); OR[k] = Rrel.as_rotvec(); Rbk = Rb_.as_matrix()
                BP[k] = tk_; BR[k] = (Rb_ * Rotation.from_matrix(AM.B0R).inv()).as_rotvec()
            else:
                BP[k] = tk_; BR[k] = a_ * Rk.as_rotvec()
                if objR0 is not None: OR[k] = Rotation.from_matrix(np.asarray(objR0[k]) @ R0o.T).as_rotvec()
            for i, g in enumerate(AM.slots):
                if g0c is not None: cb = (1 - a_) * AM.c0[g] + a_ * g0c[i]
                elif k >= k1 and on[min(k - 1, N - 1), i] and np.linalg.norm(nrm[i]) > 0:
                    w = R0o @ (pts[i] + AM.rad[g] * nrm[i]) + (objp[k] - p_start); cb = Rbk.T @ (w - tk_)
                else: cb = AM.reach[g][0] if k >= k1 else AM.c0[g]
                C[k, i] = cb
        # knot 0 is fixed (abstract.py equality rows)
        BP[0] = AM.B0p; BR[0] = 0; OP[0] = p_start; OR[0] = 0; C[0] = [AM.c0[g] for g in AM.slots]
        F = np.zeros((N, Sn, 3)); FS = np.zeros((N, self.ns, 3))
        if eon is not None: FS[eon] = [0, 0, mg / max(self.ns, 1)]
        return dict(BP=BP, BR=BR, OP=OP, OR=OR, C=C, F=F, FS=FS)

    def to_xu(self, v, mg):
        N = self.N; cur = np.concatenate([v['BP'], v['BR'], v['OP'], v['OR'], v['C'].reshape(N + 1, -1)], 1)
        prv = np.concatenate([v['BP'], v['BR'], v['C'].reshape(N + 1, -1)], 1); prv = np.vstack([prv[:1], prv[:-1]])
        X = np.concatenate([cur, prv], 1); U = np.concatenate([v['F'].reshape(N, -1), v['FS'].reshape(N, -1)], 1) / mg
        return X, U

    def from_xu(self, X, U, mg):
        N, Sn, ns = self.N, self.Sn, self.ns
        return dict(BP=X[:, 0:3], BR=X[:, 3:6], OP=X[:, 6:9], OR=X[:, 9:12], C=X[:, 12:self.nq].reshape(N + 1, Sn, 3),
                    F=U[:, :3 * Sn].reshape(N, Sn, 3) * mg, FS=U[:, 3 * Sn:].reshape(N, ns, 3) * mg)
