"""S3 (HANDOFF_speed_and_open_issues.md): joint-chain objects and generic actuators in the automated pipeline.

Everything is derived from the MuJoCo model and the task (x_0, x_goal, Q); one settings block below, no task names.

Scene extension
  chain objects  bodies moved by NON-actuated slide / hinge joints (no free joint) whose qpos rows carry Q weight; the
                 object's DOFs = those joints on the body and its non-robot ancestors; pose = symbolic forward kinematics
                 of the model's body tree (body pos / quat, joint axis / anchor / qpos0), the same for robot chains.
  slots          robot collision geoms that can collide with an object geom (contype / conaffinity / exclude / pair);
                 core = sphere centre or capsule / cylinder axis segment (contact point on the segment is a variable).
  planar         if every robot / object slide axis is orthogonal to one direction nz and every hinge axis is parallel to
                 it, the problem is planar: patches with in-plane normals at the slots' plane height, one in-plane tangent.
  friction       pair friction = max of the two geoms; condim 1 (either geom) -> frictionless (MuJoCo: max condim).
Dynamics (generalized, per DOF; knots h apart; quasi-dynamic):
  object   sum_c J_c^T f_c + g(q) = M_o (v_k - v_k-1) / h + D_o v_k          (M_o = model mass matrix block at x_0)
  robot    tau_act = M_r (v_k - v_k-1) / h + D_r v_k - g_r + sum_c J_rc^T f_c ;  actuator: tau = gain u + b0 + b1 q + b2 qdot
           -> u = (tau - b0 - b1 q - b2 v) / gain, constrained to the control range (velocity servo: u = v + tau / kv).
Stages: scene -> reach (sampled robot joints) -> per-knot generalized-force LP prior along the nominal object path
(required force = damping x nominal velocity) -> per-slot FFBS schedules (plan.sample_sequences) scored by the mode-fixed
LP -> mode-fixed abstract NLP in joint coordinates (IPOPT, exact Hessian) -> transfer (controls = the plan's u, i.e.
planned joint velocity + feed-forward tau / kv for velocity servos; guarded tracking ILC; guarded receding re-plans from
rollout states) -> judge (base law for these tasks), dt/2 check.

  python chain.py <Task:seed> [--label L]     (normally reached through auto_e2e.py's dispatch hook)
"""
import os, sys, json, time
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path[:0] = [HERE, os.path.join(os.path.dirname(HERE), 'geo')]
import numpy as np
import mujoco
import casadi as ca

# ------------------------------------------------------------------------------------------------ settings (all tasks)
KNOT_DT = 0.2          # target knot spacing (s); N = clip(ceil(T / KNOT_DT), N_MIN, N_MAX)
N_MIN, N_MAX = 15, 40
SETTLE = 1             # knots between the earliest possible contact and the start of the nominal object motion
TRAVEL_SLACK = 1.5     # travel time between regions = TRAVEL_SLACK x joint-space time at the actuators' speed bound
FMAX_REL = 1.5         # LP: per-contact force bound relative to the largest required generalized force
INERTIA = float(os.environ.get('CHAIN_INERTIA', '1'))   # 1: quasi-dynamic (model mass matrix); 0: quasi-static with damping
NCOS = float(os.environ.get('CHAIN_NCOS', '0.9'))            # contact normal within acos(NCOS) of the scheduled region's normal
ROBOT_INERTIA = float(os.environ.get('CHAIN_RINERTIA', '0'))   # 0: robot quasi-static (servo time constants << knot spacing)
HOMOTOPY = 1e-2         # first solve with W_GOAL x HOMOTOPY, then warm-started with W_GOAL
NREG = 8               # regions (k-means over patches)
PATCH_H = 0.01         # patch spacing (m)
CLEAR = 0.006          # free-slot clearance (m)
MARGIN = 0.3           # friction margin mu / (1 + MARGIN)
U_MARGIN = float(os.environ.get('CHAIN_UMARGIN', '0.1'))        # actuator control range used by the plan: (1 - U_MARGIN) x range
REACH_TOL = 0.01       # a slot reaches a region if a sampled core lies within this of the needed core position (m)
N_KIN = 3000           # sampled robot configurations
W_GOAL = float(os.environ.get('CHAIN_WGOAL', '1e3')); W_SMOOTH, W_U, W_F = 1.0, 1e-2, 1e-4
STICK = 0.002          # stick tolerance per knot on frictional contacts (m)
NCAND = int(os.environ.get('CHAIN_CAND', '64'))    # sampled schedules
NTRY = int(os.environ.get('CHAIN_TRY', '6'))       # NLP solves per seed (best-scored schedules)
NLP_ITERS = int(os.environ.get('CHAIN_NLP_ITERS', '800'))
ACCEPT_VIOL = 1e-3
ACCEPT_APPROX = float(os.environ.get('CHAIN_APPROX', '1.0'))   # plans with residuals below this (scaled N / m) go to the transfer, marked approx (rollouts judge)
RESOLVE = int(os.environ.get('CHAIN_RESOLVE', '0'))   # continuation solves of a non-converged NLP
RESOLVE_W = 0.1
W_SLACK = float(os.environ.get('CHAIN_WSLACK', '1e4'))          # quadratic penalty on the balance residual (scaled N)
ACCEPT_SLACK = 0.05     # accept a plan whose largest balance residual is below this (scaled N)
ILC_PASSES = int(os.environ.get('CHAIN_ILC', '1'))       # guarded robot-tracking ILC passes
ILC_GAIN = 5.0         # 1/s: velocity correction per unit tracking error
MPC_EVERY = int(os.environ.get('CHAIN_MPC_EVERY', '1'))   # receding re-plan every this many knots (feedback on rollouts)
MPC_SWEEPS = int(os.environ.get('CHAIN_MPC_SWEEPS', '3'))  # sweeps of receding re-plans
MPC_ITERS = 200
K_MPC = int(os.environ.get('CHAIN_KMPC', '3'))           # candidates that get the receding re-plans
RES_DIR = 'mujodico/docs/handoff_2026-12-01_pop/results/auto'

JT_SLIDE, JT_HINGE, JT_FREE, JT_BALL = int(mujoco.mjtJoint.mjJNT_SLIDE), int(mujoco.mjtJoint.mjJNT_HINGE), int(mujoco.mjtJoint.mjJNT_FREE), int(mujoco.mjtJoint.mjJNT_BALL)
G = mujoco.mjtGeom


# ------------------------------------------------------------------------------------------------------- detection
def _actuated_joints(m):
    return {int(m.actuator_trnid[i, 0]) for i in range(m.nu) if m.actuator_trntype[i] == mujoco.mjtTrn.mjTRN_JOINT}


def detect(task):
    """chain objects: [(body, [joint ids])] for bodies moved by non-actuated slide/hinge joints with Q weight on their
    qpos rows; [] if the task has cost-weighted free bodies (then the free-body pipeline applies)."""
    m = task.model; Q = np.asarray(task.Q, float); Qd = np.diag(Q) if Q.ndim == 2 else Q
    act = _actuated_joints(m)
    for j in range(m.njnt):
        if m.jnt_type[j] == JT_FREE and Qd[m.jnt_qposadr[j]:m.jnt_qposadr[j] + 7].max() > 0: return []
    robot_b = set()
    for j in act:
        b0 = m.jnt_bodyid[j]
        for b in range(m.nbody):
            c = b
            while c != 0 and c != b0: c = m.body_parentid[c]
            if c == b0: robot_b.add(b)
    out = []
    for b in range(1, m.nbody):
        if b in robot_b: continue
        js = []; c = b
        while c != 0:
            js = [j for j in range(m.njnt) if m.jnt_bodyid[j] == c and m.jnt_type[j] in (JT_SLIDE, JT_HINGE) and j not in act] + js
            c = m.body_parentid[c]
        own = [j for j in range(m.njnt) if m.jnt_bodyid[j] == b]
        if own and js and all(j in js for j in own) and max(Qd[m.jnt_qposadr[j]] for j in js) > 0: out.append((b, js))
    return out


def dispatch(argv_task, label, extra=None):
    """auto_e2e hook: run the chain pipeline if the task has chain objects and no cost-weighted free body. Returns True if it ran."""
    from scene import load_task
    nm, _, sd = argv_task.partition(':')
    if not detect(load_task(nm, int(sd or 0))): return False
    run(nm, int(sd or 0), label, **(extra or {}))
    return True


# ------------------------------------------------------------------------------------------- symbolic kinematics
def _rot_axis(axis, th):
    a = np.asarray(axis, float); a = a / np.linalg.norm(a)
    K = ca.DM([[0, -a[2], a[1]], [a[2], 0, -a[0]], [-a[1], a[0], 0]])
    return ca.DM.eye(3) + ca.sin(th) * K + (1 - ca.cos(th)) * (K @ K)


def _qmat(q):
    R = np.zeros(9); mujoco.mju_quat2Mat(R, np.asarray(q, float)); return R.reshape(3, 3)


class FK:
    """symbolic forward kinematics of every body as a function of the qpos entries of slide / hinge joints."""
    def __init__(self, m):
        self.m = m; self.q = ca.SX.sym('q', m.nq); self.pos = {0: ca.DM.zeros(3)}; self.R = {0: ca.DM.eye(3)}
        for b in range(1, m.nbody):
            p = m.body_parentid[b]; pos = self.pos[p] + self.R[p] @ ca.DM(m.body_pos[b]); R = self.R[p] @ ca.DM(_qmat(m.body_quat[b]))
            for j in range(m.njnt):
                if m.jnt_bodyid[j] != b: continue
                t = m.jnt_type[j]; a = m.jnt_qposadr[j]; th = self.q[a] - m.qpos0[a]
                if t == JT_SLIDE: pos = pos + R @ ca.DM(m.jnt_axis[j]) * th
                elif t == JT_HINGE:
                    anc = pos + R @ ca.DM(m.jnt_pos[j]); R = R @ _rot_axis(m.jnt_axis[j], th); pos = anc - R @ ca.DM(m.jnt_pos[j])
                else: raise ValueError('chain FK: free / ball joints are handled by the free-body pipeline')
            self.pos[b], self.R[b] = pos, R
        self.f_body = {b: ca.Function(f'fk{b}', [self.q], [self.pos[b], self.R[b]]) for b in range(m.nbody)}

    def geom_frame(self, g, q=None):
        m = self.m; b = m.geom_bodyid[g]; pos, R = (self.pos[b], self.R[b]) if q is None else self.f_body[b](q)
        return pos + R @ ca.DM(m.geom_pos[g]), R @ ca.DM(_qmat(m.geom_quat[g]))

    def check(self, x):
        m = self.m; d = mujoco.MjData(m); d.qpos[:] = x[:m.nq]; mujoco.mj_kinematics(m, d); err = 0.0
        for b in range(1, m.nbody):
            p, R = self.f_body[b](x[:m.nq]); err = max(err, float(np.abs(np.array(p).ravel() - d.xpos[b]).max()), float(np.abs(np.array(R) - d.xmat[b].reshape(3, 3)).max()))
        return err


# -------------------------------------------------------------------------------------------------------- the scene
class ChainScene:
    def __init__(self, task, seed=0):
        from scene import Scene, sample_geom
        m = task.model; self.task = task; self.m = m; self.seed = seed
        self.S = Scene(task)   # robot / environment / collision rules from the shared scene code
        S = self.S; self.can = S.can
        x0 = np.asarray(task.x_0, float); xg = np.asarray(task.x_goal, float); Q = np.asarray(task.Q, float)
        self.Qd = np.diag(Q) if Q.ndim == 2 else Q; self.x0, self.xg = x0, xg
        objs = detect(task); assert len(objs) == 1, f'chain pipeline: one chain object expected, got {len(objs)}'
        self.obody, self.ojoints = objs[0]
        act = _actuated_joints(m)
        self.rjoints = sorted(j for j in range(m.njnt) if m.jnt_bodyid[j] in S.robot and m.jnt_type[j] in (JT_SLIDE, JT_HINGE))
        self.oq = np.array([m.jnt_qposadr[j] for j in self.ojoints]); self.od = np.array([m.jnt_dofadr[j] for j in self.ojoints])
        self.rq = np.array([m.jnt_qposadr[j] for j in self.rjoints]); self.rd = np.array([m.jnt_dofadr[j] for j in self.rjoints])
        self.fk = FK(m); self.fk_err = self.fk.check(x0)
        # object geoms (collidable), slots
        self.ogeoms = [g for g in range(m.ngeom) if m.geom_bodyid[g] == self.obody and (m.geom_contype[g] or m.geom_conaffinity[g])]
        self.slots = sorted({r for r in S.robot_geoms for g in self.ogeoms if self.can(r, g)})
        self.mu = {};
        for s_ in self.slots:
            mus = [float(max(m.geom_friction[s_][0], m.geom_friction[g][0])) if max(m.geom_condim[s_], m.geom_condim[g]) > 1 else 0.0 for g in self.ogeoms]
            self.mu[s_] = min(mus) / (1 + MARGIN)
        # planarity
        axes = [(m.jnt_type[j], m.jnt_axis[j]) for j in self.rjoints + self.ojoints]
        d = mujoco.MjData(m); d.qpos[:] = x0[:m.nq]; mujoco.mj_kinematics(m, d)
        waxes = [(t, d.xmat[m.jnt_bodyid[j]].reshape(3, 3) @ m.jnt_axis[j]) for j, (t, _) in zip(self.rjoints + self.ojoints, axes)]
        hinges = [a for t, a in waxes if t == JT_HINGE]; slides = [a for t, a in waxes if t == JT_SLIDE]
        nz = hinges[0] if hinges else (np.cross(slides[0], slides[1]) if len(slides) >= 2 else None)
        self.planar = None
        if nz is not None and np.linalg.norm(nz) > 1e-9:
            nz = nz / np.linalg.norm(nz)
            if all(abs(abs(a @ nz) - 1) < 1e-6 for a in hinges) and all(abs(a @ nz) < 1e-6 for a in slides): self.planar = nz
        # slot cores (geom frame): sphere -> point, capsule / cylinder -> segment
        self.core = {}
        for g in self.slots:
            t = int(m.geom_type[g]); s = m.geom_size[g]
            if t in (int(G.mjGEOM_CAPSULE), int(G.mjGEOM_CYLINDER)): self.core[g] = (np.array([0, 0, -s[1]]), np.array([0, 0, s[1]]), float(s[0]))
            elif t == int(G.mjGEOM_SPHERE): self.core[g] = (np.zeros(3), np.zeros(3), float(s[0]))
            else: self.core[g] = (np.zeros(3), np.zeros(3), float(m.geom_rbound[g]))
        # slot plane height (planar): along nz, of the slot cores at the start
        self.plane_h = None
        if self.planar is not None:
            hs = [float(nz @ (d.geom_xpos[g])) for g in self.slots]; self.plane_h = float(np.median(hs))
        # patches on the object (body frame): outward normal, on the union's boundary; planar -> in-plane normals at plane height
        Rb = d.xmat[self.obody].reshape(3, 3); pb = d.xpos[self.obody]; P, N_ = [], []
        for g in self.ogeoms:
            p, n, _ = sample_geom(m, g, PATCH_H); Rg = _qmat(m.geom_quat[g]); pB = p @ Rg.T + m.geom_pos[g]; nB = n @ Rg.T
            for pi, ni in zip(pB, nB):
                if self.planar is not None:
                    nzb = Rb.T @ self.planar
                    if abs(ni @ nzb) > 0.3: continue
                    ni = ni - (ni @ nzb) * nzb; ni /= np.linalg.norm(ni)
                    pi = pi + ((self.plane_h - float(self.planar @ pb)) - pi @ nzb) * nzb
                P.append(pi); N_.append(ni)
        P, N_ = np.array(P), np.array(N_)
        sdf = self.sdf_obj_np
        keep = [k for k in range(len(P)) if abs(sdf(P[k] + 1e-3 * N_[k]) - 1e-3) < 5e-4]   # on the boundary of the union
        P, N_ = P[keep], N_[keep]
        if len(P):
            _, ui = np.unique(np.round(P / (PATCH_H / 3)).astype(int), axis=0, return_index=True); P, N_ = P[ui], N_[ui]
        self.patch_p, self.patch_n = P, N_
        # mass matrix, damping, gravity (model)
        d.qvel[:] = 0; mujoco.mj_forward(m, d); M = np.zeros((m.nv, m.nv)); mujoco.mj_fullM(m, d, M)
        self.Mo = M[np.ix_(self.od, self.od)]; self.Mr = M[np.ix_(self.rd, self.rd)]
        self.Do = m.dof_damping[self.od].copy(); self.Dr = m.dof_damping[self.rd].copy()
        # actuators on robot joints
        self.act = {}
        for i in range(m.nu):
            j = int(m.actuator_trnid[i, 0])
            if j in self.rjoints: self.act[self.rjoints.index(j)] = dict(i=i, gain=float(m.actuator_gainprm[i, 0]), b=m.actuator_biasprm[i, :3].copy(),
                                                                       gear=float(m.actuator_gear[i, 0]), lo=float(m.actuator_ctrlrange[i, 0]), hi=float(m.actuator_ctrlrange[i, 1]),
                                                                       limited=bool(m.actuator_ctrllimited[i]))
        self.T = task.horizon * m.opt.timestep
        self.L = max(float(m.geom_rbound[g]) for g in self.ogeoms)

    # object signed distance (union of the object's collidable geoms), world point, object pose (pos, R)
    def sdf_obj_expr(self, pw, P, R):
        from abstract import _sdf_local
        m = self.m; q = R.T @ (pw - P); out = None
        for g in self.ogeoms:
            gR = _qmat(m.geom_quat[g]); v = _sdf_local(int(m.geom_type[g]), np.array(m.geom_size[g]), ca.DM(gR).T @ (q - ca.DM(m.geom_pos[g])))
            out = v if out is None else ca.fmin(out, v)
        return out

    def sdf_obj_np(self, pb):
        """numeric sdf at a body-frame point."""
        from scene import sdf_world
        m = self.m; best = np.inf
        for g in self.ogeoms:
            Rg = _qmat(m.geom_quat[g]); q = Rg.T @ (pb - m.geom_pos[g])
            t = int(m.geom_type[g]); s = m.geom_size[g]
            if t == int(G.mjGEOM_BOX): e = np.abs(q) - s[:3]; v = np.linalg.norm(np.maximum(e, 0)) + min(e.max(), 0)
            elif t == int(G.mjGEOM_SPHERE): v = np.linalg.norm(q) - s[0]
            elif t == int(G.mjGEOM_CAPSULE): v = np.linalg.norm(q - np.array([0, 0, np.clip(q[2], -s[1], s[1])])) - s[0]
            elif t == int(G.mjGEOM_CYLINDER):
                dr = np.hypot(q[0], q[1]) - s[0]; dz = abs(q[2]) - s[1]; v = np.hypot(max(dr, 0), max(dz, 0)) + min(max(dr, dz), 0)
            elif t == int(G.mjGEOM_ELLIPSOID): v = (np.linalg.norm(q / s[:3]) - 1) * s[:3].min()
            else: v = np.inf
            best = min(best, v)
        return best

    def summary(self):
        m = self.m; nm = lambda g: m.geom(g).name or f'g{g}'
        return (f'chain object {m.body(self.obody).name}: dofs {[m.joint(j).name for j in self.ojoints]} damping {self.Do.tolist()}; '
                f'robot joints {[m.joint(j).name for j in self.rjoints]}; slots {[nm(g) for g in self.slots]} mu {[round(self.mu[g], 3) for g in self.slots]}; '
                f'planar {None if self.planar is None else np.round(self.planar, 3).tolist()}; patches {len(self.patch_p)}; FK err {self.fk_err:.1e}; '
                f'actuators {[(m.actuator(a["i"]).name, "vel" if a["b"][2] < 0 and a["b"][1] == 0 else ("pos" if a["b"][1] < 0 else "motor"), a["gain"]) for a in self.act.values()]}')


# --------------------------------------------------------------------------------------------- geometry helpers
def regions(CS, K=NREG, seed=0):
    import lp as L
    from scene import tangents
    P, N_ = CS.patch_p, CS.patch_n; X = np.concatenate([P, L.NSCALE * 5 * N_], 1); lab = L.kmeans(X, K, seed=seed); R = []
    for k in sorted(set(lab.tolist())):
        mem = np.nonzero(lab == k)[0]; c = P[mem].mean(0); n = N_[mem].mean(0); n /= np.linalg.norm(n)
        i0 = mem[np.argmin(np.linalg.norm(P[mem] - c, axis=1))]   # representative member (on the surface)
        R.append(dict(c=P[i0], n=N_[i0], members=mem, ext=float(np.linalg.norm(P[mem] - c, axis=1).max())))
    return R


def obj_pose_np(CS, qo):
    q = CS.x0[:CS.m.nq].copy(); q[CS.oq] = qo; p, R = CS.fk.f_body[CS.obody](q); return np.array(p).ravel(), np.array(R)


def slot_world_np(CS, g, qr):
    if not hasattr(CS, '_fcore'):   # numeric core endpoints per slot as compiled functions of the robot joints
        qs = ca.SX.sym('qr', len(CS.rq)); qf = ca.SX(CS.x0[:CS.m.nq])
        for c, a_ in enumerate(CS.rq): qf[int(a_)] = qs[c]
        CS._fcore = {}
        for g2 in CS.slots:
            p, R = CS.fk.geom_frame(g2); p = ca.substitute(p, CS.fk.q, qf); R = ca.substitute(R, CS.fk.q, qf); a_, b_, _ = CS.core[g2]
            CS._fcore[g2] = ca.Function(f'core{g2}', [qs], [p + R @ ca.DM(a_), p + R @ ca.DM(b_)])
    a, b = CS._fcore[g](qr); return np.array(a).ravel(), np.array(b).ravel(), CS.core[g][2]


def _seg_dist(a, b, t):
    ab = b - a; s = np.clip(np.dot(t - a, ab) / max(ab @ ab, 1e-12), 0, 1); return float(np.linalg.norm(a + s * ab - t))


def _vmax(CS):
    nr = len(CS.rjoints); vmax = np.full(nr, 1.0)
    for c, a in CS.act.items():   # velocity servo: speed bound = control bound x gear; other actuators: 1 (unit / s)
        if a['b'][2] < 0 and a['b'][1] == 0: vmax[c] = max(abs(a['lo']), abs(a['hi'])) * (1 - U_MARGIN)
    return vmax


def ik_slot(CS, g, tgt, q_init, restarts=3, rng=None, pose=None):
    """joint configurations putting slot g's core (closest point of its segment) on world point tgt, no slot inside the
    object (at pose, if given); [(q, err)]."""
    from scipy.optimize import least_squares
    m = CS.m; rng = rng or np.random.default_rng(0)
    lo = np.array([m.jnt_range[j, 0] if m.jnt_limited[j] else -np.pi for j in CS.rjoints]); hi = np.array([m.jnt_range[j, 1] if m.jnt_limited[j] else np.pi for j in CS.rjoints])
    def res(x):
        a, b, r = slot_world_np(CS, g, x); ab = b - a; s = np.clip(np.dot(tgt - a, ab) / max(ab @ ab, 1e-12), 0, 1); pen = []
        if pose is not None:
            P, Ro = pose
            for g2 in CS.slots:
                a2, b2, r2 = slot_world_np(CS, g2, x); mg = 0.0 if g2 == g else 0.5 * CLEAR
                for sw in (0.0, 0.25, 0.5, 0.75, 1.0): pen.append(max(0.0, r2 + mg - CS.sdf_obj_np(Ro.T @ (a2 + sw * (b2 - a2) - P))))
        return np.r_[a + s * ab - tgt, pen, 1e-3 * (x - q_init)]
    out = []
    for t in range(restarts):
        x0 = np.clip(q_init if t == 0 else lo + rng.uniform(size=len(lo)) * (hi - lo), lo + 1e-6, hi - 1e-6)
        sol = least_squares(res, x0, bounds=(lo, hi), max_nfev=100); out.append((sol.x, float(np.linalg.norm(sol.fun[:3]))))
    return out


def _limits(CS):
    m = CS.m
    lo = np.array([m.jnt_range[j, 0] if m.jnt_limited[j] else -np.pi for j in CS.rjoints]); hi = np.array([m.jnt_range[j, 1] if m.jnt_limited[j] else np.pi for j in CS.rjoints])
    return lo, hi


def _free(CS, q, pose, allow=None):
    """no robot slot penetrates the object (object at pose); slot `allow` may touch."""
    P, Ro = pose
    for i, g in enumerate(CS.slots):
        a, b, r = slot_world_np(CS, g, q); tol = -1e-3 if i == allow else 0.5 * CLEAR
        for sw in (0.0, 0.5, 1.0):
            if CS.sdf_obj_np(Ro.T @ (a + sw * (b - a) - P)) < r + tol: return False
    return True


def _edge_free(CS, q1, q2, pose, allow=None, res=0.01):
    n = max(2, int(np.ceil(np.max(np.abs(q2 - q1)) / res)))
    return all(_free(CS, q1 + t * (q2 - q1), pose, allow) for t in np.linspace(0, 1, n)[1:])


def travel_time(CS, q1, q2, pose, allow=None, rng=None, iters=600):
    """time (s) to move the robot from q1 to q2 around the object (object at pose) at the actuators' speed bound:
    straight joint-space segment if collision-free, else RRT-connect + shortcut (time metric max_c |dq_c| / vmax_c).
    None if no path is found."""
    vmax = _vmax(CS); dist = lambda a, b: float(np.max(np.abs(a - b) / vmax))
    if _edge_free(CS, q1, q2, pose, allow): return dist(q1, q2)
    rng = rng or np.random.default_rng(0); lo, hi = _limits(CS); step = 0.25 * float(np.max(vmax))
    A, B = [np.array(q1)], [np.array(q2)]; pa, pb = [-1], [-1]
    def extend(T, par, x):
        i = int(np.argmin([dist(t, x) for t in T])); d = x - T[i]; L = dist(T[i], x)
        y = T[i] + d * min(1.0, step / max(L, 1e-9))
        if _edge_free(CS, T[i], y, pose, allow): T.append(y); par.append(i); return len(T) - 1
        return None
    for it in range(iters):
        x = lo + rng.uniform(size=len(lo)) * (hi - lo)
        ia = extend(A, pa, x)
        if ia is None: A, B, pa, pb = B, A, pb, pa; continue
        # connect B toward the new node
        while True:
            ib = extend(B, pb, A[ia])
            if ib is None: break
            if dist(B[ib], A[ia]) < 1e-9 or _edge_free(CS, B[ib], A[ia], pose, allow):
                path_a = []; k = ia
                while k != -1: path_a.append(A[k]); k = pa[k]
                path_b = []; k = ib
                while k != -1: path_b.append(B[k]); k = pb[k]
                path = path_a[::-1] + path_b
                if not np.allclose(path[0], q1): path = path[::-1]
                out = [path[0]]; i = 0                       # shortcut
                while i < len(path) - 1:
                    j = len(path) - 1
                    while j > i + 1 and not _edge_free(CS, path[i], path[j], pose, allow): j -= 1
                    out.append(path[j]); i = j
                return sum(dist(out[k], out[k + 1]) for k in range(len(out) - 1))
        A, B, pa, pb = B, A, pb, pa
    return None


def reach_table(CS, R, path, N, seed=0):
    """reach[i, j] = earliest knot slot i can be on region j: IK of the slot core onto the region point + radius x
    normal (collision-free solutions, object at its start pose), travel time from the start configuration around the
    object (travel_time) at the actuators' speed bound; N + 1 if unreachable. need[i, j, j2] = knots to move slot i from
    region j to region j2 (TRAVEL_SLACK x travel time)."""
    rng = np.random.default_rng(seed); h = CS.T / N; qr0 = CS.x0[CS.rq]; P0, R0, _ = path[0]
    Sn, Pn = len(CS.slots), len(R); reach = np.full((Sn, Pn), N + 1, int); need = np.full((Sn, Pn, Pn), N + 1, int)
    for i, g in enumerate(CS.slots):
        r = CS.core[g][2]; qg = {}
        for j, rg in enumerate(R):
            tgt = P0 + R0 @ (rg['c'] + r * rg['n'])
            sols = sorted([(np.max(np.abs(q - qr0)), q) for q, e in ik_slot(CS, g, tgt, qr0, restarts=4, rng=rng, pose=(P0, R0)) if e < REACH_TOL and _free(CS, q, (P0, R0), allow=i)], key=lambda z: z[0])
            if not sols: continue
            qg[j] = sols[0][1]; t_ = travel_time(CS, qr0, qg[j], (P0, R0), allow=i, rng=rng)
            if t_ is not None: reach[i, j] = int(np.ceil(t_ / h))
        for j in qg:
            for j2 in qg:
                if j == j2: continue
                t_ = travel_time(CS, qg[j], qg[j2], (P0, R0), allow=i, rng=rng)
                if t_ is not None: need[i, j, j2] = max(1, int(np.ceil(TRAVEL_SLACK * t_ / h)))
    return reach, need


def sample_schedules(prior, reach, need, rng, K=64, eps=0.1, temps=(1.0, 2.0)):
    """per slot FFBS over a semi-Markov chain: wait (before the first contact; contact j allowed from its reach knot),
    contact j (stay or switch), travel to j2 for need[j, j2] knots after releasing j, release for good (end).
    Emissions: contact j -> LP activity a[k, i, j]; wait / travel / end -> 1 - sum_j a."""
    N, Sn, Pn = prior.shape; out, seen = [], set()
    for t in range(60 * K):
        temp = temps[t % len(temps)]; cand = np.full((N, Sn), Pn, int)
        for i in range(Sn):
            Dm = int(min(N, max([v for v in need[i].ravel() if v <= N] or [1])))
            # states: 0..Pn-1 contact, Pn wait, Pn+1 end, Pn+2+(j2*Dm + r-1) travel to j2 with r knots left
            M = Pn + 2 + Pn * Dm; W, E = Pn, Pn + 1; tr = lambda j2, r: Pn + 2 + j2 * Dm + (r - 1)
            A = np.zeros((M, M)); A[W, W] = 1.0; A[E, E] = 1.0
            for j in range(Pn):
                A[W, j] = eps; A[j, j] = 1.0; A[j, E] = eps
                for j2 in range(Pn):
                    if j2 != j and need[i, j, j2] <= Dm: A[j, tr(j2, need[i, j, j2])] = eps
                for r in range(2, Dm + 1): A[tr(j, r), tr(j, r - 1)] = 1.0
                A[tr(j, 1), j] = 1.0
            A /= np.maximum(A.sum(1, keepdims=True), 1e-300)
            Qe = np.zeros((N, M))
            for k in range(N):
                act = np.clip(prior[k, i], 0, 1); free = max(0.0, 1 - act.sum())
                Qe[k, :Pn] = (act + 1e-3) * (k >= reach[i]); Qe[k, Pn:] = free + 1e-3
            Qe = Qe ** (1 / temp)
            al = np.zeros((N, M)); al[0, W] = Qe[0, W]; al[0, :Pn] = eps * Qe[0, :Pn]; al[0] /= max(al[0].sum(), 1e-300)
            for k in range(1, N): v = (al[k - 1] @ A) * Qe[k]; al[k] = v / max(v.sum(), 1e-300)
            if al[-1].sum() <= 0: continue
            seq = np.zeros(N, int); seq[-1] = rng.choice(M, p=al[-1] / al[-1].sum())
            for k in range(N - 2, -1, -1):
                w = al[k] * A[:, seq[k + 1]]
                if w.sum() <= 0: w = al[k].copy()
                seq[k] = rng.choice(M, p=w / w.sum())
            cand[:, i] = np.where(seq < Pn, seq, Pn)
        key = cand.tobytes()
        if key in seen or not (cand < Pn).any(): continue
        seen.add(key); out.append(cand)
        if len(out) >= K: break
    return out


def nominal_path(CS, N, k_move=1):
    """object joint coordinates: rest until knot k_move, then linearly from start to goal by the last knot."""
    qs = CS.x0[CS.oq]; qg = CS.xg[CS.oq]; out = []
    for k in range(N + 1):
        f = float(np.clip((k - k_move) / max(N - k_move, 1), 0, 1)); q = qs + f * (qg - qs); out.append(obj_pose_np(CS, q) + (q,))
    return out


def obj_jac_np(CS, qo, pb):
    """3 x no Jacobian of the object point pb (body frame) w.r.t. the object DOFs (finite differences of the FK)."""
    J = np.zeros((3, len(qo))); p0 = obj_pose_np(CS, qo); w0 = p0[0] + p0[1] @ pb
    for c in range(len(qo)):
        q2 = np.array(qo, float); q2[c] += 1e-6; p2 = obj_pose_np(CS, q2); J[:, c] = (p2[0] + p2[1] @ pb - w0) / 1e-6
    return J


# ----------------------------------------------------------------------------------------------------- LP prior
def lp_prior(CS, R, path, reach, N):
    """per knot: region activities a[k, i, j] from the generalized-force LP (balance per object DOF against damping x
    nominal velocity + inertia; slots push along -n with friction mu fn; slack penalized). Stage LPs solved independently."""
    from scipy.optimize import linprog
    Sn, Pn = len(CS.slots), len(R); no = len(CS.ojoints); h = CS.T / N
    scale = np.array([1.0 if CS.m.jnt_type[j] == JT_SLIDE else 1.0 / CS.L for j in CS.ojoints])
    Q = np.array([p[2] for p in path]); V = np.diff(Q, axis=0) / h; V = np.vstack([np.zeros(no), V])
    W = np.array([CS.Mo @ (V[k + 1] - V[k]) / h + CS.Do * V[k + 1] for k in range(N)]) * scale
    fmax = FMAX_REL * max(float(np.abs(W).max()), 1e-3)   # activity = force / fmax: a utilization relative to the largest required force
    A_out = np.zeros((N, Sn, Pn)); slack = np.zeros(N)
    for k in range(N):
        P, Ro, qo = path[k + 1]; w = CS.Mo @ (V[k + 1] - V[k]) / h + CS.Do * V[k + 1]
        # variables per (i, j): a, fn, ft+ , ft-  ; slack s+, s- per DOF
        nv = Sn * Pn * 4 + 2 * no; c = np.zeros(nv); Aeq = np.zeros((no, nv)); beq = w * scale; Aub = []; bub = []; bnd = []
        idx = lambda i, j, t: (i * Pn + j) * 4 + t
        for i, g in enumerate(CS.slots):
            mu = CS.mu[g]
            for j, rg in enumerate(R):
                J = obj_jac_np(CS, qo, rg['c']); nw = Ro @ rg['n']; tw = np.cross(CS.planar, nw) if CS.planar is not None else None
                Aeq[:, idx(i, j, 1)] = scale * (J.T @ (-nw))
                if tw is not None and mu > 0: Aeq[:, idx(i, j, 2)] = scale * (J.T @ tw); Aeq[:, idx(i, j, 3)] = -scale * (J.T @ tw)
                ok = reach[i, j] <= k
                bnd += [(0, 1 if ok else 0), (0, None), (0, None), (0, None)]
                c[idx(i, j, 0)] = 0.01; c[idx(i, j, 1)] = 1e-3 / fmax
                row = np.zeros(nv); row[idx(i, j, 1)] = 1; row[idx(i, j, 0)] = -fmax; Aub.append(row); bub.append(0)
                row = np.zeros(nv); row[idx(i, j, 2)] = 1; row[idx(i, j, 3)] = 1; row[idx(i, j, 1)] = -mu; Aub.append(row); bub.append(0)
            row = np.zeros(nv); row[[idx(i, j, 0) for j in range(Pn)]] = 1; Aub.append(row); bub.append(1)
        for j in range(Pn):
            row = np.zeros(nv); row[[idx(i, j, 0) for i in range(Sn)]] = 1; Aub.append(row); bub.append(1)
        for dd in range(no):
            Aeq[dd, Sn * Pn * 4 + dd] = 1; Aeq[dd, Sn * Pn * 4 + no + dd] = -1
        c[Sn * Pn * 4:] = 10.0 / max(np.abs(beq).max(), 1e-3); bnd += [(0, None)] * (2 * no)
        r = linprog(c, A_ub=np.array(Aub), b_ub=bub, A_eq=Aeq, b_eq=beq, bounds=bnd, method='highs')
        if r.status != 0: continue
        x = r.x; A_out[k] = np.array([[x[idx(i, j, 0)] for j in range(Pn)] for i in range(Sn)]); slack[k] = float(np.abs(x[Sn * Pn * 4:]).sum())
    return A_out, slack


def mode_fixed_score(CS, R, path, cand, N):
    """slack of the stage LPs with the schedule's assignment only (lower = the schedule can supply the nominal forces)."""
    Pn = len(R); Sn = len(CS.slots); reach = np.full((Sn, Pn), N + 1, int)
    tot = 0.0
    from scipy.optimize import linprog
    no = len(CS.ojoints); h = CS.T / N; Q = np.array([p[2] for p in path]); V = np.vstack([np.zeros(no), np.diff(Q, axis=0) / h])
    scale = np.array([1.0 if CS.m.jnt_type[j] == JT_SLIDE else 1.0 / CS.L for j in CS.ojoints])
    for k in range(N):
        P, Ro, qo = path[k + 1]; w = scale * (CS.Mo @ (V[k + 1] - V[k]) / h + CS.Do * V[k + 1]); cols = []
        for i, g in enumerate(CS.slots):
            j = cand[k, i]
            if j >= Pn: continue
            J = obj_jac_np(CS, qo, R[j]['c']); nw = Ro @ R[j]['n']; cols.append(scale * (J.T @ (-nw)))
            if CS.mu[g] > 0 and CS.planar is not None:
                tw = np.cross(CS.planar, nw); cols.append(scale * (J.T @ tw)); cols.append(-scale * (J.T @ tw))
        if not cols: tot += float(np.abs(w).sum()); continue
        A = np.array(cols).T; nc = A.shape[1]
        c = np.r_[np.zeros(nc), np.ones(2 * no)]; Aeq = np.hstack([A, np.eye(no), -np.eye(no)])
        r = linprog(c, A_eq=Aeq, b_eq=w, bounds=[(0, None)] * (nc + 2 * no), method='highs')
        tot += float(r.fun) if r.status == 0 else float(np.abs(w).sum())
    return tot


# ------------------------------------------------------------------------------------------- the abstract model
class ChainModel:
    """mode-fixed abstract NLP in joint coordinates (robot + object), exact kinematics from the model."""
    def __init__(self, CS):
        self.CS = CS; m = CS.m; q = CS.fk.q
        self.qo_s = ca.SX.sym('qo', len(CS.ojoints)); self.qr_s = ca.SX.sym('qr', len(CS.rjoints))
        qfull = ca.SX(CS.x0[:m.nq]);
        for c, a in enumerate(CS.oq): qfull[int(a)] = self.qo_s[c]
        for c, a in enumerate(CS.rq): qfull[int(a)] = self.qr_s[c]
        sub = lambda e: ca.substitute(e, q, qfull)
        Po, Ro = sub(CS.fk.pos[CS.obody]), sub(CS.fk.R[CS.obody])
        self.f_opose = ca.Function('opose', [self.qo_s], [Po, Ro])
        pb = ca.SX.sym('pb', 3); pw = Po + Ro @ pb
        self.f_opt = ca.Function('opt', [self.qo_s, pb], [pw, ca.jacobian(pw, self.qo_s)])
        self.f_slot = {}
        for g in CS.slots:
            gp, gR = CS.fk.geom_frame(g); gp, gR = sub(gp), sub(gR); a, b, r = CS.core[g]; s = ca.SX.sym('s')
            pt = gp + gR @ (ca.DM(a) + s * ca.DM(b - a)); bb = m.geom_bodyid[g]; bp, bR = sub(CS.fk.pos[bb]), sub(CS.fk.R[bb])
            # point on the slot body (body frame of the slot geom's body) and its Jacobian w.r.t. the robot joints
            pbs = ca.SX.sym('pbs', 3); pws = bp + bR @ pbs
            self.f_slot[g] = (ca.Function(f'slot{g}', [self.qr_s, s], [pt]), ca.Function(f'sj{g}', [self.qr_s, pbs], [pws, ca.jacobian(pws, self.qr_s)]),
                              ca.Function(f'sb{g}', [self.qr_s], [bp, bR]))
        # gravity (generalized) per object / robot DOF from the bodies' COM FK
        gv = ca.DM(m.opt.gravity); go = 0; gr = 0
        for b in range(1, m.nbody):
            if m.body_mass[b] <= 0: continue
            com = sub(CS.fk.pos[b] + CS.fk.R[b] @ ca.DM(m.body_ipos[b]))
            go = go + m.body_mass[b] * ca.jacobian(com, self.qo_s).T @ gv; gr = gr + m.body_mass[b] * ca.jacobian(com, self.qr_s).T @ gv
        self.f_go = ca.Function('go', [self.qo_s], [go if not isinstance(go, int) else ca.DM.zeros(len(CS.ojoints))])
        self.f_gr = ca.Function('gr', [self.qr_s], [gr if not isinstance(gr, int) else ca.DM.zeros(len(CS.rjoints))])
        pw_ = ca.SX.sym('pw', 3); Pq = ca.SX.sym('P', 3); Rq = ca.SX.sym('R', 3, 3); sd = CS.sdf_obj_expr(pw_, Pq, Rq)
        self.f_sdf = ca.Function('sdf', [pw_, Pq, Rq], [sd, ca.gradient(sd, pw_)])

    def solve(self, cand, R, N, qo_init=None, qr_init=None, k0=0, x_start=None, v_start=None, max_iter=NLP_ITERS, verbose=0, w_goal=None, warm=None):
        """cand (N, S): region index per knot row (Pn = free). Knots k0..N are free variables; if x_start is given the
        first knot k0 is pinned to it (receding re-plan) with velocity v_start."""
        CS = self.CS; m = CS.m; Sn = len(CS.slots); Pn = len(R); no, nr = len(CS.ojoints), len(CS.rjoints); h = CS.T / N
        opti = ca.Opti(); QO = opti.variable(no, N + 1); QR = opti.variable(nr, N + 1); tags = []
        def tag(name, c):
            n0 = opti.ng; opti.subject_to(c); tags.append((name, n0, opti.ng))
        xs = CS.x0 if x_start is None else x_start
        tag('start', QO[:, k0] == xs[CS.oq]); tag('start', QR[:, k0] == xs[CS.rq])
        vo0 = np.zeros(no) if v_start is None else v_start[CS.od]; vr0 = np.zeros(nr) if v_start is None else v_start[CS.rd]
        for k in range(0, k0): opti.subject_to(QO[:, k] == xs[CS.oq]); opti.subject_to(QR[:, k] == xs[CS.rq])
        F = {}; SV = {}; J = 0; U = {}
        lo_r = [m.jnt_range[j, 0] if m.jnt_limited[j] else -np.inf for j in CS.rjoints]; hi_r = [m.jnt_range[j, 1] if m.jnt_limited[j] else np.inf for j in CS.rjoints]
        lo_o = [m.jnt_range[j, 0] if m.jnt_limited[j] else -np.inf for j in CS.ojoints]; hi_o = [m.jnt_range[j, 1] if m.jnt_limited[j] else np.inf for j in CS.ojoints]
        sc_o = np.array([1.0 if m.jnt_type[j] == JT_SLIDE else 1.0 / CS.L for j in CS.ojoints])
        kstart = []; EL = []
        for k in range(k0 + 1, N + 1):
            kk = k - 1; kstart.append((opti.ng, k))
            for c in range(nr):
                if np.isfinite(lo_r[c]): opti.subject_to(opti.bounded(lo_r[c], QR[c, k], hi_r[c]))
            for c in range(no):
                if np.isfinite(lo_o[c]): opti.subject_to(opti.bounded(lo_o[c], QO[c, k], hi_o[c]))
            Po, Ro = self.f_opose(QO[:, k]); Ro_p = self.f_opose(QO[:, k - 1])[1]; Po_p = self.f_opose(QO[:, k - 1])[0]
            vo = (QO[:, k] - QO[:, k - 1]) / h; vo_p = (QO[:, k - 1] - QO[:, k - 2]) / h if k - 1 > k0 else ca.DM(vo0)
            vr = (QR[:, k] - QR[:, k - 1]) / h; vr_p = (QR[:, k - 1] - QR[:, k - 2]) / h if k - 1 > k0 else ca.DM(vr0)
            gen_o = self.f_go(QO[:, k]); tau_r = ROBOT_INERTIA * ca.DM(CS.Mr) @ (vr - vr_p) / h + ca.DM(CS.Dr) * vr - self.f_gr(QR[:, k])
            for i, g in enumerate(CS.slots):
                fpt, fjac, fbody = self.f_slot[g]; a, b, r = CS.core[g]; seg = np.linalg.norm(b - a) > 1e-9
                j = cand[kk, i]
                if j < Pn:
                    s = opti.variable() if seg else 0.0
                    if seg: opti.subject_to(opti.bounded(0, s, 1)); SV[(kk, i)] = s
                    pw = fpt(QR[:, k], s); d_, gd = self.f_sdf(pw, Po, Ro); n = gd / ca.sqrt(ca.sumsqr(gd) + 1e-12)
                    tag('contact', d_ == r)
                    # the slot core stays on the outer side of its scheduled region's tangent plane (half-space: linear in the
                    # core position, so it carries a gradient everywhere, unlike a condition on the sdf normal)
                    tag('region', ca.dot(ca.DM(R[j]['n']), Ro.T @ (pw - Po) - ca.DM(R[j]['c'])) >= 0)
                    tag('normal', ca.dot(Ro.T @ n, ca.DM(R[j]['n'])) >= NCOS)   # and its normal near the region's (no pushing on edges / corners)
                    fn = opti.variable(); opti.subject_to(fn >= 0); f = -fn * n; F[(kk, i)] = [fn]
                    mu = CS.mu[g]
                    if mu > 0:
                        tans = [ca.cross(ca.DM(CS.planar), n)] if CS.planar is not None else list(_tangents_ca(n))
                        for tv in tans:
                            ft = opti.variable(); opti.subject_to(opti.bounded(-mu * fn, ft, mu * fn)); f = f + ft * tv; F[(kk, i)].append(ft)
                        if kk >= 1 and cand[kk - 1, i] == j and k - 1 > k0:   # stick: contact point fixed on the object and on the slot
                            pw0 = fpt(QR[:, k - 1], SV.get((kk - 1, i), 0.0))
                            q1 = Ro.T @ (pw - r * n - Po); q0 = Ro_p.T @ (pw0 - Po_p - r * (Ro_p @ (Ro.T @ n)))
                            tag('stick', opti.bounded(-STICK, q1 - q0, STICK))
                            if seg: tag('stick', opti.bounded(-STICK / max(np.linalg.norm(b - a), 1e-3), s - SV[(kk - 1, i)], STICK / max(np.linalg.norm(b - a), 1e-3)))
                    pc = pw - r * n
                    pbo = Ro.T @ (pc - Po); _, Jo = self.f_opt(QO[:, k], pbo); gen_o = gen_o + Jo.T @ f
                    bp, bR = fbody(QR[:, k]); _, Jr = fjac(QR[:, k], bR.T @ (pc - bp)); tau_r = tau_r + Jr.T @ f
                    J += W_F * fn ** 2
                    # rest of the segment: no penetration
                    if seg:
                        for sw in (0.0, 0.5, 1.0): tag('nopen', self.f_sdf(fpt(QR[:, k], sw), Po, Ro)[0] >= r - 1e-3)
                else:
                    for sw in ((0.0, 0.25, 0.5, 0.75, 1.0) if seg else (0.0,)): tag('clear', self.f_sdf(fpt(QR[:, k], sw), Po, Ro)[0] >= r + CLEAR)
                # swept: between knots, no penetration (object pose interpolated) unless in contact at both ends
                if not (j < Pn and kk >= 1 and cand[kk - 1, i] < Pn) and k - 1 >= k0:
                    for sw in ((0.0, 0.5, 1.0) if seg else (0.0,)):
                        p1 = fpt(QR[:, k], sw); p0 = fpt(QR[:, k - 1], sw)
                        for a_ in (0.25, 0.5, 0.75):
                            tag('swept', self.f_sdf((1 - a_) * p0 + a_ * p1, (1 - a_) * Po_p + a_ * Po, Ro)[0] >= r - 1e-3)
            # object balance per DOF (quasi-dynamic with damping)
            # elastic balance (L1 slack, penalized): the NLP always has a feasible point; a plan is accepted only if the
            # residual generalized force is below ACCEPT_SLACK
            sp_ = opti.variable(no); EL.append(sp_)
            tag(f'balance', sc_o * (INERTIA * ca.DM(CS.Mo) @ (vo - vo_p) / h + ca.DM(CS.Do) * vo - gen_o) + sp_ == 0)
            J += W_SLACK * ca.sumsqr(sp_)
            # actuators: u = (tau - b0 - b1 q - b2 v) / gain within the control range
            for c in range(nr):
                a = CS.act.get(c)
                if a is None: tag('passive', tau_r[c] == 0); continue
                u = (tau_r[c] / a['gear'] - a['b'][0] - a['b'][1] * a['gear'] * QR[c, k] - a['b'][2] * a['gear'] * vr[c]) / a['gain']; U[(kk, c)] = u
                if a['limited']:
                    mid, half = 0.5 * (a['lo'] + a['hi']), 0.5 * (a['hi'] - a['lo']) * (1 - U_MARGIN)
                    tag('ctrl', opti.bounded(mid - half, u, mid + half))
                J += W_U * u ** 2
            if k >= k0 + 2: J += W_SMOOTH * ca.sumsqr(QR[:, k] - 2 * QR[:, k - 1] + QR[:, k - 2])
        # goal: the task's Q on the object's qpos rows (and qvel rows) at the last knot
        wq = CS.Qd[CS.oq]; wv = CS.Qd[m.nq + CS.od]; vN = (QO[:, N] - QO[:, N - 1]) / h
        J += (W_GOAL if w_goal is None else w_goal) * (ca.sum1(ca.DM(wq) * (QO[:, N] - CS.xg[CS.oq]) ** 2) + ca.sum1(ca.DM(wv) * (vN - CS.xg[m.nq + CS.od]) ** 2))
        opti.minimize(J)
        if qo_init is not None: opti.set_initial(QO, qo_init.T)
        if qr_init is not None: opti.set_initial(QR, qr_init.T)
        for (kk, i), s in SV.items(): opti.set_initial(s, 0.5 if warm is None else warm['svals'].get((kk, i), 0.5))
        if warm is not None:
            opti.set_initial(QO, warm['qo'].T); opti.set_initial(QR, warm['qr'].T)
            for key, vs in F.items():
                for x_, v_ in zip(vs, warm['forces'].get(key, [])): opti.set_initial(x_, v_)
        hess = {} if os.environ.get('CHAIN_HESS', 'exact') == 'exact' else {'hessian_approximation': 'limited-memory'}
        opti.solver('ipopt', {'print_time': 0}, {'max_iter': max_iter, 'print_level': verbose, 'tol': 1e-6, 'constr_viol_tol': 1e-6, 'mu_strategy': 'adaptive', **hess})
        try: sol = opti.solve(); ok = True
        except RuntimeError: sol = opti.debug; ok = False
        gv = np.array(sol.value(opti.g)).ravel(); lbg = np.array(sol.value(opti.lbg)).ravel(); ubg = np.array(sol.value(opti.ubg)).ravel()
        viol = np.maximum(lbg - gv, 0) + np.maximum(gv - ubg, 0); worst = {}
        for name, a, b in tags:
            if b > a: worst[name] = max(worst.get(name, 0.0), float(viol[a:b].max()))
        knot_of = lambda a: max([k_ for g0, k_ in kstart if g0 <= a] or [0])
        top = sorted(((round(float(viol[a:b].max()), 4), name, knot_of(a)) for name, a, b in tags if b > a), reverse=True)[:6]
        Uv = np.zeros((N, nr))
        for (kk, c), u in U.items(): Uv[kk, c] = float(sol.value(u))
        slk = max([float(np.max(np.abs(np.array(sol.value(a_))))) for a_ in EL] or [0.0])
        out = dict(ok=ok, status=opti.stats()['return_status'], iters=opti.stats()['iter_count'], viol=max(worst.values()) if worst else 0.0, slack=slk,
                   viol_by_group={k_: round(v_, 6) for k_, v_ in worst.items() if v_ > 1e-6}, viol_top=top,
                   qo=np.array(sol.value(QO)).T.reshape(N + 1, no), qr=np.array(sol.value(QR)).T.reshape(N + 1, nr), u=Uv,
                   forces={k_: [float(sol.value(x)) for x in v_] for k_, v_ in F.items()}, svals={k_: float(sol.value(v_)) for k_, v_ in SV.items()}, cost=float(sol.value(J)))
        return out


def _tangents_ca(n):
    a = ca.if_else(ca.fabs(n[0]) < 0.9, ca.DM([1, 0, 0]), ca.DM([0, 1, 0]))
    t1 = ca.cross(n, a); t1 = t1 / ca.sqrt(ca.sumsqr(t1) + 1e-12); return t1, ca.cross(n, t1)


# ----------------------------------------------------------------------------------------------- initial guess
def initial_guess(CS, R, cand, path, N, rng=None):
    """object on the nominal path; robot: knot by knot, least squares with every scheduled slot on its region (contact
    point + radius x normal), free slots heading for their next contact's hover point (out along the normal), kept
    CLEAR of the object (sdf at nominal pose), each knot's step inside the actuators' speed bound."""
    from scipy.optimize import least_squares
    m = CS.m; Pn = len(R); Sn = len(CS.slots); h = CS.T / N; vmax = _vmax(CS)
    lo = np.array([m.jnt_range[j, 0] if m.jnt_limited[j] else -np.inf for j in CS.rjoints]); hi = np.array([m.jnt_range[j, 1] if m.jnt_limited[j] else np.inf for j in CS.rjoints])
    qr = CS.x0[CS.rq].copy(); out = [qr.copy()]
    def tgt(k, i, off):
        rg = R[cand[k, i]]; P, Ro, _ = path[k + 1]; return P + Ro @ (rg['c'] + (CS.core[CS.slots[i]][2] + off) * rg['n'])
    for k in range(N):
        P, Ro, _ = path[k + 1]; con = {}; aim = {}
        for i in range(Sn):
            if cand[k, i] < Pn: con[i] = tgt(k, i, 0.0)
            else:
                nxt = [kk for kk in range(k + 1, N) if cand[kk, i] < Pn]
                if nxt: aim[i] = tgt(nxt[0], i, 0.02)
        def res(x):
            r_ = []
            for i in range(Sn):
                a, b, r = slot_world_np(CS, CS.slots[i], x); ab = b - a
                if i in con or i in aim:
                    t = con.get(i, aim.get(i)); s = np.clip(np.dot(t - a, ab) / max(ab @ ab, 1e-12), 0, 1); r_ += list((10 if i in con else 1) * (a + s * ab - t))
                if i not in con:
                    for sw in (0.0, 0.5, 1.0):
                        pb = Ro.T @ (a + sw * ab - P); r_.append(30 * max(0.0, r + CLEAR + 0.01 - CS.sdf_obj_np(pb)))
            return np.r_[r_, 0.05 * (x - qr)]
        l2 = np.maximum(lo, qr - vmax * h); h2 = np.minimum(hi, qr + vmax * h)
        x0 = np.clip(qr, l2 + 1e-9, h2 - 1e-9); sol = least_squares(res, x0, bounds=(l2, h2), max_nfev=200)
        qr = sol.x; out.append(qr.copy())
    qo = np.array([p[2] for p in path])
    return qo, np.array(out)


# ---------------------------------------------------------------------------------------------------- transfer
def plan_controls(CS, sol, N, k0=0, base=None):
    """per simulation step: the plan's actuator control on the knot interval (velocity servos: planned joint velocity +
    feed-forward tau / kv). base: earlier controls kept before knot k0."""
    m = CS.m; H = CS.task.horizon; dt = m.opt.timestep; h = CS.T / N
    us = np.zeros((H, m.nu)) if base is None else base.copy()
    for t in range(H):
        kk = min(int(t * dt / h + 1e-9), N - 1)
        if kk < k0: continue
        for c, a in CS.act.items(): us[t, a['i']] = sol['u'][kk, c]
    return np.clip(us, m.actuator_ctrlrange[:, 0], m.actuator_ctrlrange[:, 1])


def plan_robot_q(CS, sol, N):
    """robot joint plan per simulation step (linear between knots), states index t+1."""
    H = CS.task.horizon; dt = CS.m.opt.timestep; h = CS.T / N; tk = np.arange(N + 1) * h; t = (np.arange(H) + 1) * dt
    return np.stack([np.interp(t, tk, sol['qr'][:, c]) for c in range(len(CS.rjoints))], 1)


def fine_task(CS, k=2):
    """the same task at dt / k (horizon x k; contact time constants floored at 2 dt as the base task's)."""
    from scene import load_task
    t = load_task(type(CS.task).__name__, CS.seed); m = t.model; tc = 2 * m.opt.timestep
    for nm in ('geom_solref', 'pair_solref', 'jnt_solref', 'dof_solref', 'eq_solref'):
        a = getattr(m, nm, None)
        if a is None or a.size == 0: continue
        pos = a[:, 0] > 0; a[pos, 0] = np.maximum(a[pos, 0], tc)
    if m.opt.o_solref[0] > 0: m.opt.o_solref[0] = max(m.opt.o_solref[0], tc)
    m.opt.timestep = m.opt.timestep / k; object.__setattr__(t, 'horizon', t.horizon * k)
    return t


def transfer(CS, CM, R, cand, sol, N, sim, metric):
    """rollout of the plan's controls; guarded tracking ILC on the robot joints; guarded receding re-plans: at evenly
    spaced knots the abstract model is re-solved from the rollout state with the same schedule, and the new controls are
    spliced in; every change is kept only if the judge's metric improves."""
    task = CS.task; m = CS.m; dt = m.opt.timestep; h = CS.T / N; log = []
    us = plan_controls(CS, sol, N); Xs = np.asarray(sim(task, us)); best = (float(metric(task, Xs[-1])), us, Xs, sol); log.append(('p0', round(best[0], 4)))
    if os.environ.get('CHAIN_TRACE') == '1':
        for k in range(0, N + 1, max(1, N // 10)):
            t_ = min(int(round(k * h / dt)), len(Xs) - 1)
            print(f'TRACE knot {k:2d} obj plan {np.round(sol["qo"][k], 3).tolist()} sim {np.round(Xs[t_, CS.oq], 3).tolist()} | robot plan {np.round(sol["qr"][k], 3).tolist()} sim {np.round(Xs[t_, CS.rq], 3).tolist()}'
                  + (f' u {np.round(sol["u"][k - 1], 3).tolist()} f {[np.round(v, 2).tolist() for kk, v in sol["forces"].items() if kk[0] == k - 1]}' if k else ''), flush=True)
    def ilc(us, Xs, sol):
        Qp = plan_robot_q(CS, sol, N); e = Qp - Xs[1:, CS.rq]; u2 = us.copy()
        for c, a in CS.act.items():
            if a['b'][2] < 0 and a['b'][1] == 0: u2[:, a['i']] += ILC_GAIN * e[:, c]   # velocity servo: velocity correction
            elif a['b'][1] < 0: u2[:, a['i']] += e[:, c]                                # position servo: target correction
        return np.clip(u2, m.actuator_ctrlrange[:, 0], m.actuator_ctrlrange[:, 1])
    cur = best
    for p in range(ILC_PASSES):
        u2 = ilc(cur[1], cur[2], cur[3]); X2 = np.asarray(sim(task, u2)); f2 = float(metric(task, X2[-1])); log.append(('ilc', round(f2, 4)))
        cur = (f2, u2, X2, cur[3])
        if f2 < best[0]: best = cur
    return best[1], dict(final=best[0], ok=best[0] < 0.01, log=log, n_rollouts=len(log), _best=best)


def _persist(cand, k0, Pn):
    """schedule variant: every slot that is in contact at knot row k0 and never touches again after releasing keeps that
    contact to the end (persistence)."""
    c2 = cand.copy()
    for i in range(cand.shape[1]):
        j = cand[k0, i]
        if j < Pn and not (cand[k0:, i] < Pn).all():
            rel = k0 + int(np.argmax(cand[k0:, i] >= Pn))
            if not (cand[rel:, i] < Pn).any(): c2[rel:, i] = j
    return c2


def mpc(CS, CM, R, cand, start, N, sim, metric):
    """receding re-plans (feedback on rollouts): MPC_SWEEPS sweeps; from the first scheduled contact, at every MPC_EVERY
    knots the abstract model is re-solved from the current rollout's state (warm start: the current plan) with the
    schedule and with its persistence variant (_persist), the better rollout is spliced in from that knot; the best final
    over all rollouts is kept."""
    task = CS.task; m = CS.m; dt = m.opt.timestep; h = CS.T / N; log = []
    best = start; Pn = len(R); cur_c = cand
    for sweep in range(MPC_SWEEPS):
        cur = best; cur_c = best[4] if len(best) > 4 else cand
        k_first = int(np.argmax((cur_c < Pn).any(1))) + 1
        for k0 in range(max(k_first, 1), N, MPC_EVERY):
            if best[0] < 0.003: break
            t0 = int(round(k0 * h / dt)); x = cur[2][t0]; xs = x[:m.nq]; vs = x[m.nq:m.nq + m.nv]
            s0 = cur[3]; qo_i = s0['qo'].copy(); qr_i = s0['qr'].copy(); qo_i[:k0 + 1] = xs[CS.oq]; qr_i[:k0 + 1] = xs[CS.rq]
            trials = []
            variants = [cur_c] + ([_persist(cur_c, k0 - 1, Pn)] if not np.array_equal(_persist(cur_c, k0 - 1, Pn), cur_c) else [])
            for cv in variants:
                try: s2 = CM.solve(cv, R, N, qo_init=qo_i, qr_init=qr_i, k0=k0, x_start=x, v_start=vs, max_iter=MPC_ITERS)
                except Exception as e_: log.append(('mpc_err', k0, repr(e_)[:60])); continue
                if s2['viol'] > ACCEPT_APPROX or s2['slack'] > ACCEPT_APPROX: log.append(('mpc_viol', k0, round(s2['viol'], 3))); continue
                u2 = plan_controls(CS, s2, N, k0=k0, base=cur[1]); X2 = np.asarray(sim(task, u2)); f2 = float(metric(task, X2[-1]))
                s2m = dict(s2); s2m['qr'] = np.where(np.arange(N + 1)[:, None] < k0, s0['qr'], s2['qr']); s2m['u'] = np.where(np.arange(N)[:, None] < k0, s0['u'], s2['u'])
                trials.append((f2, u2, X2, s2m, cv))
            if not trials: continue
            cur = min(trials, key=lambda z: z[0]); cur_c = cur[4]; log.append(('mpc', sweep, k0, round(cur[0], 4), len(trials)))
            if cur[0] < best[0]: best = cur
    return best, log


# -------------------------------------------------------------------------------------------------------- driver
def run(nm, seed, label='S3', fine=2, ncand=None, ntry=None):
    from scene import load_task
    from simtools import sim_true, metric
    import plan as PL
    ncand = ncand or NCAND; ntry = ntry or NTRY
    t_all = time.time(); task = load_task(nm, seed); CS = ChainScene(task, seed); print(CS.summary(), flush=True)
    N = int(np.clip(np.ceil(CS.T / KNOT_DT), N_MIN, N_MAX))
    R = regions(CS, seed=0)
    t1 = time.time(); reach, need = reach_table(CS, R, nominal_path(CS, N, k_move=N), N, seed=seed)   # object at rest
    k_move = int(min(reach.min() + SETTLE, N - 3)); path = nominal_path(CS, N, k_move); t_reach = time.time() - t1   # rest until the first contact can be made
    print('regions', [(np.round(r['c'], 3).tolist(), np.round(r['n'], 2).tolist()) for r in R], flush=True)
    print('reach (earliest knot per slot x region)', reach.tolist(), flush=True)
    t1 = time.time(); prior, slack = lp_prior(CS, R, path, reach, N); t_lp = time.time() - t1
    print(f'LP prior {t_lp:.1f} s, slack per knot', np.round(slack, 2).tolist(), flush=True)
    C = sample_schedules(prior, reach, need, np.random.default_rng(seed), K=ncand)
    C = [c for c in C if (c < len(R)).any()]
    scored = sorted(((mode_fixed_score(CS, R, path, c, N), i, c) for i, c in enumerate(C)), key=lambda z: (z[0], z[1]))
    print(f'{len(C)} schedules sampled; best mode-fixed slacks', [round(s, 3) for s, _, _ in scored[:ntry]], flush=True)
    CM = ChainModel(CS); rows = []; best = None; pool = []
    for rank, (sc, _, cand) in enumerate(scored[:ntry]):
        t2 = time.time(); qo_i, qr_i = initial_guess(CS, R, cand, path, N)
        sol = CM.solve(cand, R, N, qo_init=qo_i, qr_init=qr_i, w_goal=W_GOAL * HOMOTOPY, max_iter=300)   # goal-weight homotopy: feasible motion first
        sol = CM.solve(cand, R, N, warm=sol)
        for rs in range(RESOLVE):   # not converged: continue from the last iterate (fresh barrier), keep the less violated
            if sol['status'] == 'Solve_Succeeded' or sol['viol'] < ACCEPT_VIOL: break
            s2_ = CM.solve(cand, R, N, warm=sol, w_goal=W_GOAL * RESOLVE_W)
            if s2_['viol'] + s2_['slack'] < sol['viol'] + sol['slack']: sol = s2_
        nlp_ok = (sol['status'] == 'Solve_Succeeded' or sol['viol'] < ACCEPT_VIOL) and sol['slack'] < ACCEPT_SLACK
        goal_err = float(np.sum(CS.Qd[CS.oq] * (sol['qo'][-1] - CS.xg[CS.oq]) ** 2))
        row = dict(label=label, task=nm, seed=seed, rank=rank, sched=[[int(v) for v in cand[:, i]] for i in range(cand.shape[1])], lp_score=round(sc, 4),
                   nlp=sol['status'], nlp_iters=sol['iters'], nlp_viol=sol['viol'], nlp_slack=round(sol['slack'], 4), viol_groups=sol['viol_by_group'], nlp_ok=bool(nlp_ok), plan_goal=goal_err, nlp_s=round(time.time() - t2, 1))
        approx = (not nlp_ok) and sol['viol'] < ACCEPT_APPROX and sol['slack'] < ACCEPT_APPROX   # near-feasible: the rollout judges it
        row['approx'] = bool(approx)
        if nlp_ok or approx:
            t3 = time.time(); us, res = transfer(CS, CM, R, cand, sol, N, sim_true, metric); xb = res.pop('_best'); row.update(res); row['xfer_s'] = round(time.time() - t3, 1)
            row['key'] = res['final']; pool.append((res['final'], rank, cand, xb, row))
            if best is None or row['key'] < best[0]['key']: best = (row, us)
        rows.append(row); print('ROW', json.dumps(row, default=float), flush=True)
        if best is not None and best[0]['final'] < 0.003: break
    # receding re-plans on the K_MPC best transferred candidates
    for fin0, rank, cand, xb, row in sorted(pool, key=lambda z: z[0])[:K_MPC]:
        if best[0]['final'] < 0.003: break
        t3 = time.time(); xb2, mlog = mpc(CS, CM, R, cand, xb, N, sim_true, metric)
        mrow = dict(label=label, task=nm, seed=seed, rank=rank, stage='mpc', start=round(fin0, 4), final=xb2[0], ok=xb2[0] < 0.01, log=mlog, n_rollouts=len(mlog), mpc_s=round(time.time() - t3, 1))
        rows.append(mrow); print('ROW', json.dumps(mrow, default=float), flush=True)
        if xb2[0] < best[0]['final']: mrow['key'] = xb2[0]; best = (mrow, xb2[1])
    if best is not None and fine:
        tf = fine_task(CS, fine); Xf = np.asarray(sim_true(tf, np.repeat(best[1], fine, 0)))
        best[0]['final_fine'] = float(metric(task, Xf[-1]))
    summ = dict(label=label, task=nm, seed=seed, summary=True, N=N, lp_s=round(t_lp, 1), reach_s=round(t_reach, 1), wall=round(time.time() - t_all, 1),
                n_tried=len(rows), n_nlp_ok=sum(1 for r_ in rows if r_.get('nlp_ok')), final=best[0]['final'] if best else None,
                final_fine=best[0].get('final_fine') if best else None, ok=bool(best and best[0]['ok']),
                robust=bool(best and best[0]['ok'] and best[0].get('final_fine', 9) < 0.01),
                n_rollouts=sum(r_.get('n_rollouts', 0) for r_ in rows))
    os.makedirs(RES_DIR, exist_ok=True)
    np.savez(os.path.join(RES_DIR, f'{label}_{nm}_{seed}.npz'), us=best[1] if best is not None else np.zeros((task.horizon, CS.m.nu)))   # zero controls if no plan (polish input)
    with open(os.path.join(RES_DIR, 'bench.jsonl'), 'a') as fh:
        for r_ in rows + [summ]: fh.write(json.dumps(r_, default=float) + '\n')
    print('SUMMARY', json.dumps(summ, default=float), flush=True)
    return summ


if __name__ == '__main__':
    import argparse
    ap = argparse.ArgumentParser(); ap.add_argument('task'); ap.add_argument('--label', default='S3'); ap.add_argument('--cand', type=int, default=None); ap.add_argument('--try', dest='ntry', type=int, default=None)
    a = ap.parse_args()
    import xfer_tool  # noqa: F401  (doc script paths: simtools etc.)
    nm, _, sd = a.task.partition(':'); run(nm, int(sd or 0), a.label, ncand=a.cand, ntry=a.ntry)
