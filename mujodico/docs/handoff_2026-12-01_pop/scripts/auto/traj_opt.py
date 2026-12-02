"""Mode-fixed trajectory optimization (HANDOFF_auto_geometry.md, replaces the per-knot refinement and the timing / approach
rules). Built from the MuJoCo scene and the task only; the contact assignment per knot comes from the sampler.

Variables, knots k = 1..N (knot 0 = the start state): robot joints q_k; object position p_k and rotation vector r_k (relative
to the start orientation); per assigned contact a 3D force (world); per support point a 3D force (world).
Knot constraints: assigned contact at signed distance -DEPTH with its normal on the assigned region's side; friction
pyramid (margin) and fn >= FN_MIN mg; every non-assigned robot geom >= CLEAR from the object and >= 0 from the environment;
support points >= 0 above the environment, support force only when touching (fn_s x gap <= COMP); quasi-static force +
torque balance about the CoM. Interval constraints: |q_k+1 - q_k| <= v_max h; contact points fixed on the object while a
contact persists (|delta| <= STICK); clearance at the interval midpoint. Objective: task goal cost on the final object
position + joint smoothness + small forces. IPOPT via CasADi (L-BFGS Hessian); block finite-difference Jacobians with the
exact sparsity. Knot durations fixed in this version (h = T / N).
"""
import time
import numpy as np
import mujoco
import casadi as ca
import scipy.sparse as sp
from scipy.spatial.transform import Rotation
from scene import sdf_world
from kin import slot_core
import refine as RF

DEPTH, CLEAR, STICK, COMP = 0.002, 0.006, 0.003, 1e-4
FN_MIN, MARGIN, NCOS = 0.05, 0.3, 0.7
V_SLIDE, V_HINGE = 0.3, 3.0      # joint speed limits (m/s, rad/s): settings, one value for all tasks
W_GOAL, W_SMOOTH, W_F, W_ROT = 1e3, 1.0, 1e-3, 1.0


class TrajOpt:
    def __init__(self, S, IKs, B, cand, X0, path0, T):
        self.S, self.IKs, self.B, self.cand = S, IKs, B, cand; m = S.m; self.m = m; self.d = IKs.d
        o = S.objects[0]; self.o = o; self.og = o['geoms']; self.mg = 9.81 * o['mass']; self.N = N = cand.shape[0]
        self.nr = len(IKs.joints); self.h = T / N; self.Pn = len(B['R'])
        self.mu = B['mu'] * (1 + 0.3) / (1 + MARGIN)       # model friction with margin
        self.R0 = Rotation.from_matrix(path0[0][1]); self.p0 = path0[0][0].copy(); self.q0 = X0[0].copy()
        self.vmax = np.array([V_SLIDE if m.jnt_type[j] == mujoco.mjtJoint.mjJNT_SLIDE else V_HINGE for j in IKs.joints])
        # support points: up to 4 spread out (farthest point) from the scene's resting set
        sp_ = [s_['p'] for s_ in o['supports']]
        if sp_:
            sel = [0]
            while len(sel) < min(4, len(sp_)):
                dd = np.min(np.linalg.norm(np.array(sp_)[:, None] - np.array(sp_)[sel][None], axis=-1), axis=1); sel.append(int(np.argmax(dd)))
            self.sup = [o['supports'][i] for i in sel]
        else: self.sup = []
        self.ns = len(self.sup)
        self.env_pairs = IKs.env_pairs
        self.obj_pairs = [(g, e) for g in S.robot_geoms for e in self.og if S.can(g, e)]
        self.con = [[i for i in range(cand.shape[1]) if cand[k, i] < self.Pn] for k in range(N)]   # knot k+1 contacts
        # variable layout per knot block
        self.bsz = [self.nr + 6 + 3 * len(self.con[k]) + 3 * self.ns for k in range(N)]
        self.boff = np.r_[0, np.cumsum(self.bsz)]; self.nz = int(self.boff[-1])
        self.X0, self.path0 = X0, path0

    # ---------------------------------------------------------------- unpacking
    def blk(self, z, k):   # k = 0..N-1 -> knot k+1
        b = z[self.boff[k]:self.boff[k + 1]]; nr = self.nr; nc = len(self.con[k])
        q = b[:nr]; p = b[nr:nr + 3]; r = b[nr + 3:nr + 6]
        F = b[nr + 6:nr + 6 + 3 * nc].reshape(nc, 3); FS = b[nr + 6 + 3 * nc:].reshape(self.ns, 3)
        return q, p, r, F, FS

    def pose(self, p, r): return (p, (Rotation.from_rotvec(r) * self.R0).as_matrix())

    # ---------------------------------------------------------------- per-knot constraints
    def knot_cons(self, k, b):
        q, p, r, F, FS = b; m, d = self.m, self.d; P = self.pose(p, r); self.IKs.set(q, P)
        eq, iq = [], []; com = P[0] + P[1] @ self.o['com']; ftot = np.array([0, 0, -self.mg]); ttot = np.zeros(3); asg = set()
        for c, i in enumerate(self.con[k]):
            g = self.B['slots'][i]; asg.add(g)
            dist, po, n = RF._pair(m, d, g, self.og)
            eq.append(100 * (dist + DEPTH))
            nreg = P[1] @ self.B['R'][self.cand[k, i]]['n']; iq.append(n @ nreg - NCOS)
            f = F[c]; fn = -f @ n; T1 = np.cross(n, [1.0, 0, 0] if abs(n[0]) < 0.9 else [0, 1.0, 0]); T1 /= np.linalg.norm(T1); T2 = np.cross(n, T1)
            iq += [(fn - FN_MIN * self.mg) / self.mg, (self.mu * fn - f @ T1) / self.mg, (self.mu * fn + f @ T1) / self.mg,
                   (self.mu * fn - f @ T2) / self.mg, (self.mu * fn + f @ T2) / self.mg]
            ftot = ftot + f; ttot = ttot + np.cross(po - com, f)
        for (g, e) in self.obj_pairs:   # clearance of non-assigned robot geoms from the object
            if g in asg: continue
            iq.append(100 * (mujoco.mj_geomDistance(m, d, g, e, 0.1, None) - CLEAR))
        for (g, e) in self.env_pairs:
            iq.append(100 * mujoco.mj_geomDistance(m, d, g, e, 0.1, None))
        for s_, fs in zip(self.sup, FS):
            pw = P[0] + P[1] @ s_['p']; e = s_['other']; gap = sdf_world(m, d, e, pw)
            ne = np.array([sdf_world(m, d, e, pw + dv) - gap for dv in np.eye(3) * 1e-4]) / 1e-4; ne /= max(np.linalg.norm(ne), 1e-9)
            fn = fs @ ne; T1 = np.cross(ne, [1.0, 0, 0] if abs(ne[0]) < 0.9 else [0, 1.0, 0]); T1 /= np.linalg.norm(T1); T2 = np.cross(ne, T1)
            mus = s_['mu'] / (1 + MARGIN)
            iq += [100 * gap, fn / self.mg, (mus * fn - fs @ T1) / self.mg, (mus * fn + fs @ T1) / self.mg,
                   (mus * fn - fs @ T2) / self.mg, (mus * fn + fs @ T2) / self.mg, (COMP - fn / self.mg * max(gap, 0.0) * 100)]
            ftot = ftot + fs; ttot = ttot + np.cross(pw - com, fs)
        eq += list(ftot / self.mg) + list(ttot / (self.mg * 0.05))
        return eq, iq

    def contact_points(self, k, b):
        q, p, r, F, FS = b; P = self.pose(p, r); self.IKs.set(q, P); out = {}
        for c, i in enumerate(self.con[k]):
            dist, po, n = RF._pair(self.m, self.d, self.B['slots'][i], self.og); out[i] = P[1].T @ (po - P[0])
        return out

    def interval_cons(self, k, bA, bB):
        """between knot k (bA; k = -1 means the start state) and knot k+1 (bB)."""
        qA, pA, rA = bA[:3]; qB, pB, rB = bB[:3]; iq = []
        dq = (qB - qA) / (self.vmax * self.h); iq += list(1 - dq) + list(1 + dq)
        if k >= 0:   # sticking: same slot, same region at both knots -> contact point fixed on the object
            ka, kb = k, k + 1
            same = [i for i in self.con[ka] if i in self.con[kb] and self.cand[ka, i] == self.cand[kb, i]]
            if same:
                ca_, cb_ = self.contact_points(ka, bA), self.contact_points(kb, bB)
                for i in same:
                    dd = (cb_[i] - ca_[i]) / STICK; iq += list(1 - dd) + list(1 + dd)
        # midpoint clearance for pairs not assigned at either end
        asg = {self.B['slots'][i] for kk in (k, k + 1) if 0 <= kk < self.N for i in self.con[kk]}
        P = self.pose(0.5 * (pA + pB), 0.5 * (rA + rB)); self.IKs.set(0.5 * (qA + qB), P)
        for (g, e) in self.obj_pairs:
            if g in asg: continue
            iq.append(100 * (mujoco.mj_geomDistance(self.m, self.d, g, e, 0.1, None) - 0.5 * CLEAR))
        return iq

    # ---------------------------------------------------------------- assembly
    def start_block(self): return (self.q0, self.p0, np.zeros(3), np.zeros((0, 3)), np.zeros((self.ns, 3)))

    def all_cons(self, z):
        rows = []; kinds = []; deps = []
        for k in range(self.N):
            e, i_ = self.knot_cons(k, self.blk(z, k)); rows += e + i_; kinds += [0] * len(e) + [1] * len(i_); deps += [(k,)] * (len(e) + len(i_))
        for k in range(-1, self.N - 1):
            bA = self.start_block() if k < 0 else self.blk(z, k); i_ = self.interval_cons(k, bA, self.blk(z, k + 1))
            rows += i_; kinds += [1] * len(i_); deps += [tuple(x for x in (k, k + 1) if x >= 0)] * len(i_)
        return np.array(rows), np.array(kinds), deps

    def objective(self, z):
        q, p, r, F, FS = self.blk(z, self.N - 1); pg = self.o['goal'][:3]
        f = W_GOAL * np.sum((p - pg) ** 2) + W_ROT * np.sum(r ** 2)
        Q = [self.q0] + [self.blk(z, k)[0] for k in range(self.N)]
        for k in range(1, self.N): f += W_SMOOTH * np.sum((Q[k + 1] - 2 * Q[k] + Q[k - 1]) ** 2)
        for k in range(self.N): f += W_F * np.sum(self.blk(z, k)[3] ** 2) / self.mg ** 2
        return f

    def grad(self, z, eps=1e-6):
        g = np.zeros_like(z); f0 = self.objective(z)
        for j in range(len(z)):   # objective is cheap (no MuJoCo calls)
            zz = z.copy(); zz[j] += eps; g[j] = (self.objective(zz) - f0) / eps
        return g

    def build_sparsity(self, z):
        _, kinds, deps = self.all_cons(z); rows, cols = [], []
        for ri, dp in enumerate(deps):
            for k in dp:
                for c in range(self.boff[k], self.boff[k + 1]): rows.append(ri); cols.append(c)
        M = sp.csc_matrix((np.ones(len(rows)), (rows, cols)), shape=(len(deps), self.nz)); M.sort_indices()
        self.Jsp = M; self.kinds = kinds; self.deps = deps
        self.row_of_knot = [[ri for ri, dp in enumerate(deps) if k in dp] for k in range(self.N)]
        return ca.Sparsity(M.shape[0], M.shape[1], M.indptr.tolist(), M.indices.tolist())

    def jac(self, z, eps=1e-6):
        g0, _, _ = self.all_cons(z); J = self.Jsp.copy().astype(float); J.data[:] = 0.0; Jl = J.tolil()
        for k in range(self.N):
            rows = self.row_of_knot[k]
            for c in range(self.boff[k], self.boff[k + 1]):
                zz = z.copy(); zz[c] += eps; g1 = self.cons_rows(zz, k)
                for ri, v in zip(rows, (g1 - g0[rows]) / eps): Jl[ri, c] = v
        J2 = Jl.tocsc(); J2.sort_indices()
        # map onto the declared pattern (explicit zeros kept)
        out = self.Jsp.copy().astype(float); out.data[:] = 0.0
        J2c = J2.tocoo(); pos = {(r_, c_): v for r_, c_, v in zip(J2c.row, J2c.col, J2c.data)}
        Mc = self.Jsp.tocoo(); data = np.array([pos.get((r_, c_), 0.0) for r_, c_ in zip(Mc.row, Mc.col)])
        return sp.csc_matrix((data, (Mc.row, Mc.col)), shape=self.Jsp.shape)

    def cons_rows(self, z, k):
        """the constraint rows that depend on knot block k (knot k and the intervals touching it), others from the cache."""
        return self.all_cons_partial(z, k)[0][self.row_of_knot[k]]

    def all_cons_partial(self, z, k):
        """all constraint rows with only those touching block k recomputed (others copied from the cache)."""
        rows = []
        for kk in range(self.N):
            if kk == k: e, i_ = self.knot_cons(kk, self.blk(z, kk)); rows += e + i_
            else: rows += self._cache_knot[kk]
        for kk in range(-1, self.N - 1):
            if k in (kk, kk + 1):
                bA = self.start_block() if kk < 0 else self.blk(z, kk); rows += self.interval_cons(kk, bA, self.blk(z, kk + 1))
            else: rows += self._cache_int[kk + 1]
        return np.array(rows), None, None

    def refresh_cache(self, z):
        self._cache_knot = []; self._cache_int = []
        for k in range(self.N): e, i_ = self.knot_cons(k, self.blk(z, k)); self._cache_knot.append(e + i_)
        for k in range(-1, self.N - 1):
            bA = self.start_block() if k < 0 else self.blk(z, k); self._cache_int.append(self.interval_cons(k, bA, self.blk(z, k + 1)))

    # ---------------------------------------------------------------- initial guess and solve
    def init(self, forces=None):
        z = np.zeros(self.nz)
        for k in range(self.N):
            b0 = self.boff[k]; z[b0:b0 + self.nr] = self.X0[k + 1]; p, R = self.path0[k + 1]
            z[b0 + self.nr:b0 + self.nr + 3] = p; z[b0 + self.nr + 3:b0 + self.nr + 6] = (Rotation.from_matrix(R) * self.R0.inv()).as_rotvec()
            nc = len(self.con[k])
            for c, i in enumerate(self.con[k]):
                f = forces.get((k, i)) if forces else None
                z[b0 + self.nr + 6 + 3 * c:b0 + self.nr + 9 + 3 * c] = f if f is not None else np.zeros(3)
            if self.ns:   # supports carry the weight while the object rests
                fs = np.tile([0, 0, self.mg / self.ns], self.ns) if not self.con[k] else np.zeros(3 * self.ns)
                z[b0 + self.nr + 6 + 3 * nc:self.boff[k + 1]] = fs
        return z

    def bounds(self):
        lo = np.full(self.nz, -np.inf); hi = np.full(self.nz, np.inf)
        for k in range(self.N):
            b0 = self.boff[k]; lo[b0:b0 + self.nr] = self.IKs.lo; hi[b0:b0 + self.nr] = self.IKs.hi
            lo[b0 + self.nr + 6:self.boff[k + 1]] = -20 * self.mg; hi[b0 + self.nr + 6:self.boff[k + 1]] = 20 * self.mg
        return lo, hi

    def solve(self, z0, max_iter=300, verbose=0):
        t0 = time.perf_counter(); spJ = self.build_sparsity(z0); g0, kinds, _ = self.all_cons(z0); m_ = len(g0); n_ = self.nz
        me = self
        class G(ca.Callback):
            def __init__(s): ca.Callback.__init__(s); s.refs = []; s.construct('g', {})
            def get_n_in(s): return 1
            def get_n_out(s): return 1
            def get_sparsity_in(s, i): return ca.Sparsity.dense(n_, 1)
            def get_sparsity_out(s, i): return ca.Sparsity.dense(m_, 1)
            def eval(s, a): z = np.array(a[0]).ravel(); return [me.all_cons(z)[0]]
            def has_jacobian(s): return True
            def get_jacobian(s, name, inames, onames, opts):
                class Jc(ca.Callback):
                    def __init__(t): ca.Callback.__init__(t); t.construct(name, opts)
                    def get_n_in(t): return 2
                    def get_n_out(t): return 1
                    def get_sparsity_in(t, i): return ca.Sparsity.dense(n_, 1) if i == 0 else ca.Sparsity(m_, 1)
                    def get_sparsity_out(t, i): return spJ
                    def eval(t, a):
                        z = np.array(a[0]).ravel(); me.refresh_cache(z); J = me.jac(z)
                        return [ca.DM(spJ, J.data)]
                j = Jc(); s.refs.append(j); return j
        class Fo(ca.Callback):
            def __init__(s): ca.Callback.__init__(s); s.refs = []; s.construct('f', {})
            def get_n_in(s): return 1
            def get_n_out(s): return 1
            def get_sparsity_in(s, i): return ca.Sparsity.dense(n_, 1)
            def get_sparsity_out(s, i): return ca.Sparsity.dense(1, 1)
            def eval(s, a): return [me.objective(np.array(a[0]).ravel())]
            def has_jacobian(s): return True
            def get_jacobian(s, name, inames, onames, opts):
                class Jc(ca.Callback):
                    def __init__(t): ca.Callback.__init__(t); t.construct(name, opts)
                    def get_n_in(t): return 2
                    def get_n_out(t): return 1
                    def get_sparsity_in(t, i): return ca.Sparsity.dense(n_, 1) if i == 0 else ca.Sparsity.dense(1, 1)
                    def get_sparsity_out(t, i): return ca.Sparsity.dense(1, n_)
                    def eval(t, a): return [ca.DM(me.grad(np.array(a[0]).ravel())).T]
                j = Jc(); s.refs.append(j); return j
        self._g, self._f = G(), Fo()
        zs = ca.MX.sym('z', n_)
        solver = ca.nlpsol('to', 'ipopt', {'x': zs, 'f': self._f(zs), 'g': self._g(zs)},
                           {'ipopt.hessian_approximation': 'limited-memory', 'ipopt.max_iter': max_iter, 'ipopt.print_level': verbose,
                            'print_time': 0, 'ipopt.tol': 1e-4, 'ipopt.constr_viol_tol': 1e-3, 'ipopt.mu_strategy': 'adaptive'})
        lo, hi = self.bounds(); lbg = np.zeros(m_); ubg = np.where(kinds == 0, 0.0, np.inf)
        r = solver(x0=np.clip(z0, lo, hi), lbx=lo, ubx=hi, lbg=lbg, ubg=ubg)
        z = np.array(r['x']).ravel(); g, _, _ = self.all_cons(z)
        viol = float(max(np.max(np.abs(g[kinds == 0])) if (kinds == 0).any() else 0.0, max(0.0, -np.min(g[kinds == 1])) if (kinds == 1).any() else 0.0))
        st = solver.stats()
        return z, dict(status=st['return_status'], iters=st['iter_count'], viol=viol, obj=float(r['f']), t=time.perf_counter() - t0, nz=n_, ncons=m_)

    def unpack_plan(self, z):
        """X (N+1, nr), path [(p, R)], forces {(k, i): world f}, cps {(k, i): (p_body, n_body)} for plan.controls."""
        X = [self.q0]; path = [self.pose(self.p0, np.zeros(3))]; forces, cps = {}, {}
        for k in range(self.N):
            q, p, r, F, FS = self.blk(z, k); X.append(q); P = self.pose(p, r); path.append(P); self.IKs.set(q, P)
            for c, i in enumerate(self.con[k]):
                dist, po, n = RF._pair(self.m, self.d, self.B['slots'][i], self.og)
                forces[(k, i)] = F[c]; cps[(k, i)] = (P[1].T @ (po - P[0]), P[1].T @ n)
        return np.array(X), path, forces, cps
