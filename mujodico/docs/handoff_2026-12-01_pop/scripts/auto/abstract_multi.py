"""S4 (HANDOFF_speed_and_open_issues.md): multi-body abstract model -- every passive body gets a pose trajectory.

Extends abstract.AbstractModel (imported, not edited) from ONE moved object to all passive bodies of the scene:
  bodies    the TOOL = the passive body the robot slots can touch (abstract.AbstractModel's object, free joint);
            every other body with un-actuated joints and collision geoms: free joint -> pose (position, rotation vector);
            slide joints -> one coordinate per joint (pose = start + sum axis_j (q_j - q0_j), orientation fixed), with the
            joint's damping, range, stiffness and the body's gravcomp from the model. (Hinge / ball DOFs: not modelled ->
            the body stays static environment; logged.)
  contacts  every collidable pair (contype / conaffinity / exclude / pair), each with a mode per knot:
              robot slot <-> tool             as abstract.py (scheduled on = stick, off = clearance, swept clearance)
              body <-> environment           support points (the tool: scene supports; others: sphere / capsule centres
                                             with radius, else surface samples near the environment at the start)
              body <-> body                  point side = a sphere / capsule geom of one body (centre(s), radius),
                                             distance side = the other body's colliding geom (analytic sdf)
              slide-joint limits             a limit force >= 0 at either bound
            modes: 0 off (gap >= 0 (+clearance), no force), 1 stick (gap 0, force in the friction pyramid, contact material
            points fixed on both bodies within STICK per knot), 2 slide (gap 0, force in the pyramid, friction opposes the
            relative slip), 3 free (relaxed complementarity fn * gap <= COMP, friction opposes slip) -- 'free' is the
            backup (b) of HANDOFF_general_pipeline section 6 (environment-only smoothing), used for target bodies' own
            environment contacts while they move. Friction: max of the two geoms' (MuJoCo default), 0 for condim 1, margin.
  balance   per body and knot: free bodies force + torque about the centre of mass; slide bodies generalized force per
            joint: axis . (contact forces + (1 - gravcomp) m g) + limit force - damping qdot - stiffness (q - ref) = 0.
            Body-body forces equal and opposite.
  goal      the task's cost on the passive bodies' qpos rows (Q diagonal, normalized by its largest position weight) at the
            last knot -- no prescribed path for any body; the tool's path is free.
Continuity (speed limits, stick tolerance, swept clearance), base / slot reach, rigid slot pairs: from abstract.py's
settings (V_*, STICK, CLEAR, FN_MIN, MARGIN, W_*).
"""
import os
import numpy as np
import mujoco
import casadi as ca
from scipy.spatial.transform import Rotation
import abstract as AB
from abstract import _rodrigues, _tangents, _sdf_local
from scene import sample_geom, quat_mat, G

GAP_NEAR = 0.003      # surface samples within this of the environment at the start are support candidates (as scene.py)
BB_CLEAR = 0.001      # clearance of an off body-body candidate (m)
W_TURN = float(os.environ.get('S4_WTURN', '1.0'))   # cost per rad^2 of a free body's rotation per knot (setting)
W_PATH = 1.0          # smoothness weight of passive-body paths (relative to abstract.W_SMOOTH)
COMP = AB.COMP
BREAK = os.environ.get('S4_BREAK', '1') == '1'   # an environment contact that breaks leaves along its normal: tangential
                                                 # displacement of the material point <= the opened gap (setting)
PIVOT = os.environ.get('S4_PIVOT', '1') == '1'   # colinear point-contact grasps act as a hinge about their line (setting)
PIVOT_TOL = 0.008     # m: grasp cores within this of their principal line count as colinear
ROBOT_MARGIN = float(os.environ.get('S4_RMARGIN', str(AB.MARGIN)))   # friction margin of robot-tool contacts (setting under test)
PAIR_MU = os.environ.get('S4_PAIRMU', '1') == '1'   # slot-tool friction by MuJoCo's pair rule (setting)
ROT_TOL = AB.STICK / 0.05   # rad per knot: in-hand rotation tolerance (stick tolerance over a 5 cm lever)
INHAND = os.environ.get('S4_INHAND', 'rigid')   # 'rigid': a slot in contact at two consecutive knots keeps its place in the
                                                # base frame (the held tool is reoriented by the base, not by the weak
                                                # finger servos); 'free': abstract.py's per-slot reach boxes only (setting)


def _geom_frame(m, g):
    return np.array(m.geom_pos[g], float), quat_mat(m.geom_quat[g])


def _point_side(m, g):
    """(body-frame core points, radius) of a sphere / capsule geom, else None."""
    t = int(m.geom_type[g]); p, R = _geom_frame(m, g); s = m.geom_size[g]
    if t == G.mjGEOM_SPHERE: return [p], float(s[0])
    if t == G.mjGEOM_CAPSULE: return [p + R[:, 2] * z for z in (-s[1], 0.0, s[1])], float(s[0])
    return None


class MultiModel(AB.AbstractModel):
    def __init__(self, S, K_, nsamp=3000, seed=0, log=print):
        super().__init__(S, K_, nsamp, seed)
        m = self.m; d = mujoco.MjData(m); q0 = np.array(S.task.x_0[:m.nq], float); d.qpos[:] = q0; mujoco.mj_kinematics(m, d)
        self.log = log; self.q0 = q0
        coll = lambda g: bool(m.geom_contype[g] or m.geom_conaffinity[g])
        tool_b = self.o['body']
        # ---------------------------------------------------------------- passive bodies (the tool first)
        bodies = [dict(body=tool_b, name=m.body(tool_b).name, kind='free', tool=True, qadr=self.o['qadr'],
                       geoms=[g for g in range(m.ngeom) if m.geom_bodyid[g] == tool_b and coll(g)])]
        for b in range(1, m.nbody):
            if b in S.robot or b == tool_b: continue
            js = [j for j in range(m.njnt) if m.jnt_bodyid[j] == b]
            gs = [g for g in range(m.ngeom) if m.geom_bodyid[g] == b and coll(g)]
            if not js or not gs: continue
            ty = {int(m.jnt_type[j]) for j in js}
            if ty == {int(mujoco.mjtJoint.mjJNT_FREE)}:
                bodies.append(dict(body=b, name=m.body(b).name, kind='free', tool=False, qadr=int(m.jnt_qposadr[js[0]]), geoms=gs))
            elif ty == {int(mujoco.mjtJoint.mjJNT_SLIDE)}:
                bodies.append(dict(body=b, name=m.body(b).name, kind='slide', tool=False, geoms=gs, joints=js))
            else: log(f'abstract_multi: body {m.body(b).name} joint types {ty} not modelled (static environment)')
        for B_ in bodies:
            b = B_['body']; B_['mass'] = float(m.body_subtreemass[b]); B_['com'] = np.array(m.body_ipos[b], float)
            B_['P0'] = d.xpos[b].copy(); B_['R0'] = d.xmat[b].reshape(3, 3).copy(); B_['gc'] = float(m.body_gravcomp[b])
            if B_['kind'] == 'slide':
                js = B_['joints']; B_['A'] = np.array([d.xaxis[j] for j in js]).T
                B_['qa'] = [int(m.jnt_qposadr[j]) for j in js]; B_['qs'] = np.array([q0[a] for a in B_['qa']])
                B_['damp'] = np.array([m.dof_damping[m.jnt_dofadr[j]] for j in js]); B_['stiff'] = np.array([m.jnt_stiffness[j] for j in js])
                B_['qref'] = np.array([m.qpos_spring[a] for a in B_['qa']])
                B_['lim'] = [(m.jnt_range[j] if m.jnt_limited[j] else None) for j in js]
        self.bodies = bodies
        pgeoms = {g for B_ in bodies for g in B_['geoms']}; self.pgeoms = pgeoms
        self.true_env = [e for e in S.env_geoms if e not in pgeoms]
        # the tool's environment = true environment only (other passive bodies are modelled, not static)
        self.env_geom_ids = [e for e in self.env_geom_ids if e not in pgeoms]
        self.env = [(int(m.geom_type[e]), np.array(m.geom_size[e]), np.array(d.geom_xpos[e]), np.array(d.geom_xmat[e]).reshape(3, 3)) for e in self.env_geom_ids]
        self._build_fns()
        # ---------------------------------------------------------------- per-geom sdf functions (body frame -> world)
        ps = ca.MX.sym('p', 3); Ps = ca.MX.sym('P', 3); Rs = ca.MX.sym('R', 3, 3); self._fg = {}
        def f_geom(g):
            if g not in self._fg:
                gp, gR = _geom_frame(m, g); q = ca.DM(gR).T @ (Rs.T @ (ps - Ps) - ca.DM(gp))
                v = _sdf_local(int(m.geom_type[g]), np.array(m.geom_size[g]), q)
                self._fg[g] = ca.Function(f'g{g}', [ps, Ps, Rs], [v, ca.gradient(v, ps)])
            return self._fg[g]
        self.f_geom = f_geom
        def f_envset(E):
            out = None
            for e in E:
                v = _sdf_local(int(m.geom_type[e]), np.array(m.geom_size[e]), ca.DM(d.geom_xmat[e].reshape(3, 3)).T @ (ps - ca.DM(d.geom_xpos[e])))
                out = v if out is None else ca.fmin(out, v)
            return ca.Function('e', [ps], [out, ca.gradient(out, ps)])
        # ---------------------------------------------------------------- contact candidates
        self.envc = []      # dict(bi, pts (body frame), r, f (env sdf fn), mu, name)
        for s_, sp in enumerate(self.sup):     # tool supports (scene), radius 0
            self.envc.append(dict(bi=0, p=np.array(sp['p'], float), r=0.0, f=self.f_env, mu=sp['mu'], name=f"tool sup{s_} {sp['other_name']}"))
        for bi, B_ in enumerate(bodies):
            if bi == 0: continue
            Rb, pb = B_['R0'], B_['P0']
            for g in B_['geoms']:
                E = [e for e in self.true_env if S.can(g, e)]
                if not E: continue
                fe = f_envset(E); mu = max(max(float(m.geom_friction[g][0]), float(m.geom_friction[e][0])) for e in E)
                if int(m.geom_condim[g]) == 1: mu = 0.0
                ps_ = _point_side(m, g)
                if ps_ is not None:
                    for p in ps_[0]: self.envc.append(dict(bi=bi, p=p, r=ps_[1], f=fe, mu=mu, name=f"{B_['name']}:{m.geom(g).name}-env"))
                else:
                    P, Nn, _ = sample_geom(m, g, 0.006); gp, gR = _geom_frame(m, g); P = P @ gR.T + gp
                    gaps = np.array([float(fe(pb + Rb @ p)[0]) for p in P]); near = P[gaps <= gaps.min() + GAP_NEAR]
                    sel = [0]
                    while len(sel) < min(4, len(near)):
                        dd = np.min(np.linalg.norm(near[:, None] - near[sel][None], axis=-1), axis=1); sel.append(int(np.argmax(dd)))
                    for i in sel: self.envc.append(dict(bi=bi, p=near[i], r=0.0, f=fe, mu=mu, name=f"{B_['name']}:{m.geom(g).name}-env"))
        self.bbc = []       # dict(a (point-side body), pa (body frame), r, b (sdf-side body), gb, mu)
        bidx = {B_['body']: i for i, B_ in enumerate(bodies)}
        for ia, A_ in enumerate(bodies):
            for ib, B_ in enumerate(bodies):
                if ib <= ia: continue
                for ga in A_['geoms']:
                    for gb in B_['geoms']:
                        if not S.can(ga, gb): continue
                        mu = 0.0 if min(int(m.geom_condim[ga]), int(m.geom_condim[gb])) == 1 else max(float(m.geom_friction[ga][0]), float(m.geom_friction[gb][0]))
                        pb_ = _point_side(m, gb); pa_ = _point_side(m, ga)
                        if pb_ is not None: pts, r, a, b, gs, gp_ = pb_[0], pb_[1], ib, ia, ga, gb
                        elif pa_ is not None: pts, r, a, b, gs, gp_ = pa_[0], pa_[1], ia, ib, gb, ga
                        else: log(f'abstract_multi: pair {m.geom(ga).name}-{m.geom(gb).name}: no sphere / capsule side, not modelled'); continue
                        for p in pts: self.bbc.append(dict(a=a, p=np.array(p), r=r, b=b, g=gs, gp=gp_, mu=mu, name=f"{bodies[a]['name']}:{m.geom(gp_).name}-{bodies[b]['name']}:{m.geom(gs).name}"))
        # joint-limit candidates (body, joint, side -1 lower / +1 upper)
        self.limc = [(bi, j, sd_) for bi, B_ in enumerate(bodies) if B_['kind'] == 'slide' for j, lim in enumerate(B_['lim']) if lim is not None for sd_ in (-1, 1)]
        # robot slots that can touch a non-tool passive body: clearance only (no robot contact modelled there)
        self.slot_clear = [(i, bi, g) for i, sg in enumerate(self.slots) for bi, B_ in enumerate(bodies) if bi > 0 for g in B_['geoms'] if S.can(sg, g)]
        # targets: non-tool bodies whose qpos rows carry cost weight
        Qd = np.diag(np.asarray(S.task.Q)) if np.ndim(S.task.Q) == 2 else np.asarray(S.task.Q); self.Qd = Qd
        xg = np.asarray(S.task.x_goal, float)
        for B_ in bodies:
            rows = list(range(B_['qadr'], B_['qadr'] + 7)) if B_['kind'] == 'free' else B_['qa']
            B_['w'] = Qd[rows].copy(); B_['goal'] = xg[rows].copy(); B_['start'] = q0[rows].copy()
            B_['target'] = (not B_['tool']) and B_['w'].max() > 0 and np.abs(B_['goal'] - B_['start']).max() > 1e-6
        self.wpos_max = max([B_['w'][:3].max() if B_['kind'] == 'free' else B_['w'].max() for B_ in bodies] + [1e-9])

    def describe(self):
        m = self.m; L = [f"bodies: " + ', '.join(f"{B_['name']}({B_['kind']}{', tool' if B_['tool'] else ''}{', target' if B_['target'] else ''}, {B_['mass'] * 1e3:.0f} g)" for B_ in self.bodies)]
        L.append('env candidates: ' + ', '.join(sorted({c['name'] for c in self.envc})) + f' ({len(self.envc)})')
        L.append('body-body candidates: ' + ', '.join(c['name'] + f" mu {c['mu']:.2f}" for c in self.bbc))
        for B_ in self.bodies:
            if B_['kind'] == 'slide': L.append(f"  {B_['name']}: damping {B_['damp']}, range {B_['lim']}, gravcomp {B_['gc']}")
        if self.slot_clear: L.append(f'slot clearances to other bodies: {len(self.slot_clear)}')
        return '\n'.join(L)

    # ------------------------------------------------------------------------------------------------- poses
    def pose_np(self, bi, x):
        """numpy pose (P, R) of body bi from its coordinates x (free: (p, rotvec rel. start); slide: q)."""
        B_ = self.bodies[bi]
        if B_['kind'] == 'free': return np.asarray(x[:3], float), Rotation.from_rotvec(x[3:6]).as_matrix() @ B_['R0']
        return B_['P0'] + B_['A'] @ (np.asarray(x, float) - B_['qs']), B_['R0']

    def solve_multi(self, on, T, sched, grasp0, init, max_iter=1000, verbose=0):
        """on: (N, Sn) robot schedule (as abstract.solve). sched: dict(env=(N, nenv) modes, bb=(N, nbb) modes).
        grasp0: static grasp (base p, base rotvec, cores). init: dict(paths=[(N+1) x coords per body], base=[(N+1) (P, rotvec)],
        cores=(N+1, Sn, 3) base frame) initial guess."""
        S_, m = self.S, self.m; N, Sn = on.shape; h = T / N; bodies = self.bodies; nb = len(bodies)
        pivot = None   # pinch axis (base frame) when the held slots' grasp cores are colinear within PIVOT_TOL
        con = [i for i in range(Sn) if on[-1, i]]
        if PIVOT and len(con) >= 2:
            Cg = np.asarray(grasp0[2])[con]; Cc = Cg - Cg.mean(0); sv, Vt = np.linalg.svd(Cc, full_matrices=True)[1:]
            if np.abs(Cc @ Vt[1]).max() < PIVOT_TOL and np.abs(Cc @ Vt[2]).max() < PIVOT_TOL: pivot = Vt[0]
        self.last_pivot = pivot
        emode = np.asarray(sched['env'], int); bmode = np.asarray(sched['bb'], int)
        opti = ca.Opti(); self._tags = []; _sub = opti.subject_to
        kcur = [0]
        def tag(name, c):
            n0 = opti.ng; _sub(c); self._tags.append((name, n0, opti.ng, kcur[0]))
        BP = opti.variable(3, N + 1); BR = opti.variable(3, N + 1); C = [opti.variable(3, N + 1) for _ in range(Sn)]
        X = []
        for B_ in bodies: X.append(opti.variable(6 if B_['kind'] == 'free' else len(B_['qa']), N + 1))
        def pose(bi, k):
            B_ = bodies[bi]; x = X[bi][:, k]
            if B_['kind'] == 'free': return x[:3], _rodrigues(x[3:6]) @ ca.DM(B_['R0'])
            return ca.DM(B_['P0']) + ca.DM(B_['A']) @ (x - ca.DM(B_['qs'])), ca.DM(B_['R0'])
        o = self.o; mg0 = 9.81 * o['mass']
        # slot friction: MuJoCo's pair rule (max of the two geoms) over the tool geoms the slot can touch (abstract.py: min
        # over all tool geoms, which a low-friction working geom -- spatula blade 0.3, bristles 0.5 -- drags down)
        mu_s = [(max(max(float(m.geom_friction[g][0]), float(m.geom_friction[sg][0])) for g in o['geoms'] if S_.can(sg, g)) if PAIR_MU
                 else min(float(m.geom_friction[g][0]) for g in o['geoms'])) / (1 + ROBOT_MARGIN) for sg in self.slots]
        F = {(k, i): opti.variable(3) for k in range(N) for i in range(Sn) if on[k, i]}
        FE = {(k, c): opti.variable(3) for k in range(N) for c in range(len(self.envc)) if emode[k, c]}
        FB = {(k, c): opti.variable(3) for k in range(N) for c in range(len(self.bbc)) if bmode[k, c]}
        lmode = np.asarray(sched.get('lim', np.zeros((N, len(self.limc)))), int)
        env_prev = np.asarray(sched.get('env0', np.zeros(len(self.envc))), int); bb_prev = np.asarray(sched.get('bb0', np.zeros(len(self.bbc))), int)
        LAM = {(k, c): opti.variable() for k in range(N) for c in range(len(self.limc)) if lmode[k, c]}
        # start conditions
        opti.subject_to(BP[:, 0] == self.B0p); opti.subject_to(BR[:, 0] == 0)
        for i, g in enumerate(self.slots): opti.subject_to(C[i][:, 0] == self.c0[g])
        for bi, B_ in enumerate(bodies):
            opti.subject_to(X[bi][:, 0] == (ca.DM(np.r_[B_['P0'], 0, 0, 0]) if B_['kind'] == 'free' else ca.DM(B_['qs'])))
        Pp = {(bi, k): pose(bi, k) for bi in range(nb) for k in range(N + 1)}
        J = 0
        mgs = [9.81 * max(B_['mass'], 1e-3) for B_ in bodies]
        for k in range(N + 1):
            kcur[0] = k
            Rb = _rodrigues(BR[:, k]) @ ca.DM(self.B0R)
            opti.subject_to(opti.bounded(self.bp_lo, BP[:, k], self.bp_hi)); opti.subject_to(opti.bounded(self.br_lo, BR[:, k], self.br_hi))
            for i, g in enumerate(self.slots):
                mu_, U, lo, hi = self.reach[g]; tag('reach', opti.bounded(lo, ca.DM(U) @ (C[i][:, k] - mu_), hi))
            for a, b, v in self.rigid: tag('rigid', C[a][:, k] - C[b][:, k] == v)
            for bi, B_ in enumerate(bodies):   # joint ranges (hard bounds)
                if B_['kind'] == 'slide':
                    for j, lim in enumerate(B_['lim']):
                        if lim is not None: opti.subject_to(opti.bounded(lim[0], X[bi][j, k], lim[1]))
            if k == 0: continue
            kk = k - 1
            ftot = [ca.DM([0, 0, -mgs[bi] * (1 - bodies[bi]['gc'])]) for bi in range(nb)]; tq = [ca.DM.zeros(3) for _ in range(nb)]
            cw = [Pp[(bi, k)][0] + Pp[(bi, k)][1] @ ca.DM(bodies[bi]['com']) for bi in range(nb)]
            def add(bi, f, pw):
                ftot[bi] = ftot[bi] + f; tq[bi] = tq[bi] + ca.cross(pw - cw[bi], f)
            OP, Ro = Pp[(0, k)]; OPp, Rop = Pp[(0, k - 1)]
            # ---- robot slots <-> tool (abstract.py)
            for i, g in enumerate(self.slots):
                pw = BP[:, k] + Rb @ C[i][:, k]; r = self.rad[g]
                tag('slot-env', self.sdf_env(pw)[0] >= r)
                d_, gd = self.sdf_obj(pw, OP, Ro)
                if on[kk, i]:
                    tag('contact', d_ == r); n = gd / ca.sqrt(ca.sumsqr(gd) + 1e-12)
                    f = F[(kk, i)]; fn = -ca.dot(f, n); t1, t2 = _tangents(n); tag('fn_min', fn >= AB.FN_MIN * mg0)
                    for tt in (t1, t2): opti.subject_to(opti.bounded(-mu_s[i] * fn, ca.dot(f, tt), mu_s[i] * fn))
                    add(0, f, pw - r * n); J += AB.W_F * ca.sumsqr(f) / mg0 ** 2
                else: tag('clear', d_ >= r + AB.CLEAR)
                if AB.SWEPT and not (on[kk, i] and kk >= 1 and on[kk - 1, i]):
                    Rbp = _rodrigues(BR[:, k - 1]) @ ca.DM(self.B0R); pw0 = BP[:, k - 1] + Rbp @ C[i][:, k - 1]
                    for s_w in (0.25, 0.5, 0.75):
                        tag('swept', self.sdf_obj((1 - s_w) * pw0 + s_w * pw, (1 - s_w) * OPp + s_w * OP, Ro)[0] >= r)
                for i2, bi, g2 in self.slot_clear:
                    if i2 == i: tag('slot-body clear', self.f_geom(g2)(pw, *Pp[(bi, k)])[0] >= r + AB.CLEAR)
            for pts_b, rb_ in self.body_pts:
                for p_ in pts_b: tag('body clear', self.sdf_obj(BP[:, k] + Rb @ ca.DM(p_), OP, Ro)[0] >= rb_)
            held = [i for i in range(Sn) if on[kk, i] and kk >= 1 and on[kk - 1, i]]
            if INHAND == 'rigid' and len(held) >= 2:   # a held tool does not turn in the hand ...
                Rbp_ = _rodrigues(BR[:, k - 1]) @ ca.DM(self.B0R)
                if pivot is None: tag('grasp rigid rot', opti.bounded(-ROT_TOL, ca.reshape(Rb.T @ Ro - Rbp_.T @ Rop, 9, 1), ROT_TOL))
                else:   # ... except about the line through nearly colinear point contacts (no torsional friction: a hinge)
                    tag('grasp pivot', opti.bounded(-ROT_TOL, Ro.T @ Rb @ ca.DM(pivot) - Rop.T @ Rbp_ @ ca.DM(pivot), ROT_TOL))
            if kk >= 1:
                Rb_prev = _rodrigues(BR[:, k - 1]) @ ca.DM(self.B0R)
                for i, g in enumerate(self.slots):
                    if on[kk, i] and on[kk - 1, i]:
                        pw = BP[:, k] + Rb @ C[i][:, k]; pw0 = BP[:, k - 1] + Rb_prev @ C[i][:, k - 1]
                        tag('contact stick', opti.bounded(-AB.STICK, Ro.T @ (pw - OP) - Rop.T @ (pw0 - OPp), AB.STICK))
                        if INHAND == 'rigid': tag('grasp rigid', opti.bounded(-AB.STICK, C[i][:, k] - C[i][:, k - 1], AB.STICK))
            # ---- body <-> environment
            for c, ec in enumerate(self.envc):
                bi = ec['bi']; P_, R_ = Pp[(bi, k)]; P0_, R0_ = Pp[(bi, k - 1)]
                cwp = P_ + R_ @ ca.DM(ec['p']); gap, ge = ec['f'](cwp); gap = gap - ec['r']; ne = ge / ca.sqrt(ca.sumsqr(ge) + 1e-12)
                md = emode[kk, c]
                if md == 0:
                    tag('env clear', gap >= 0)
                    if BREAK and (emode[kk - 1, c] if kk >= 1 else env_prev[c]):   # breaking contact: leave along the normal
                        xm = cwp - ec['r'] * ne; slip = xm - (P0_ + R0_ @ (R_.T @ (xm - P_))); st = slip - ca.dot(slip, ne) * ne
                        tag('env break', ca.sumsqr(st) <= (gap + AB.STICK) ** 2)
                    continue
                fs = FE[(kk, c)]; fn = ca.dot(fs, ne); mus = ec['mu'] / (1 + AB.MARGIN); u1, u2 = _tangents(ne)
                x_c = cwp - ec['r'] * ne                                    # contact point (world)
                opti.subject_to(fn >= 0)
                for uu in (u1, u2): opti.subject_to(opti.bounded(-mus * fn, ca.dot(fs, uu), mus * fn))
                add(bi, fs, x_c)
                if md == 3: tag('env gap', gap >= 0); tag('env comp', fn * gap <= COMP * mgs[bi])
                else: tag('env contact', gap == 0)
                if (emode[kk - 1, c] if kk >= 1 else env_prev[c]) and mus > 0:
                    qm = R_.T @ (x_c - P_); slip = x_c - (P0_ + R0_ @ qm)          # material point displacement
                    if md == 1: tag('env stick', opti.bounded(-AB.STICK, slip, AB.STICK))
                    else: tag('env slide', ca.dot(fs - fn * ne, slip) <= 0)
            # ---- body <-> body (force fb acts on the point-side body a, -fb on b)
            for c, bc in enumerate(self.bbc):
                a, b = bc['a'], bc['b']; Pa, Ra = Pp[(a, k)]; Pb, Rbb = Pp[(b, k)]
                pa = Pa + Ra @ ca.DM(bc['p']); dd, gd = self.f_geom(bc['g'])(pa, Pb, Rbb); n = gd / ca.sqrt(ca.sumsqr(gd) + 1e-12)
                md = bmode[kk, c]
                if md == 0:
                    tag('bb clear', dd >= bc['r'] + BB_CLEAR)
                if md == 0 or not (bmode[kk - 1, c] if kk >= 1 else bb_prev[c]):      # swept: no penetration along the segment
                    Pa0, Ra0 = Pp[(a, k - 1)]; Pb0, Rb0 = Pp[(b, k - 1)]; pa0 = Pa0 + Ra0 @ ca.DM(bc['p'])
                    for s_w in (0.25, 0.5, 0.75):
                        tag('bb swept', self.f_geom(bc['g'])((1 - s_w) * pa0 + s_w * pa, (1 - s_w) * Pb0 + s_w * Pb, Rbb)[0] >= bc['r'] - 1e-4)
                if md == 0: continue
                fb = FB[(kk, c)]; fn = ca.dot(fb, n); mub = bc['mu'] / (1 + AB.MARGIN); t1, t2 = _tangents(n)
                x_c = pa - bc['r'] * n
                tag('bb fn_min', fn >= 0.1 * AB.FN_MIN * min(mgs[a], mgs[b]))
                for tt in (t1, t2): opti.subject_to(opti.bounded(-mub * fn, ca.dot(fb, tt), mub * fn))
                if md == 3: tag('bb gap', dd >= bc['r']); tag('bb comp', fn * (dd - bc['r']) <= COMP * min(mgs[a], mgs[b]))
                else: tag('bb contact', dd == bc['r'])
                add(a, fb, x_c); add(b, -fb, x_c); J += AB.W_F * ca.sumsqr(fb) / min(mgs[a], mgs[b]) ** 2
                if (bmode[kk - 1, c] if kk >= 1 else bb_prev[c]) and mub > 0:
                    Pa0, Ra0 = Pp[(a, k - 1)]; Pb0, Rb0 = Pp[(b, k - 1)]
                    slip = (x_c - (Pa0 + Ra0 @ (Ra.T @ (x_c - Pa)))) - (x_c - (Pb0 + Rb0 @ (Rbb.T @ (x_c - Pb))))
                    if md == 1: tag('bb stick', opti.bounded(-AB.STICK, slip, AB.STICK))
                    else: tag('bb slide', ca.dot(fb - fn * n, slip) <= 0)
            # ---- balance per body
            for bi, B_ in enumerate(bodies):
                if B_['kind'] == 'free':
                    tag('balance F', ftot[bi] / mgs[bi] == 0); tag('balance T', tq[bi] / (mgs[bi] * 0.05) == 0)
                else:
                    x, xp = X[bi][:, k], X[bi][:, k - 1]
                    for j in range(len(B_['qa'])):
                        gen = ca.dot(ca.DM(B_['A'][:, j]), ftot[bi]) - B_['damp'][j] * (x[j] - xp[j]) / h - B_['stiff'][j] * (x[j] - B_['qref'][j])
                        for c, (bl, jl, sd_) in enumerate(self.limc):
                            if bl != bi or jl != j or (kk, c) not in LAM: continue
                            lam = LAM[(kk, c)]; bound = B_['lim'][j][0 if sd_ < 0 else 1]; opti.subject_to(lam >= 0)
                            tag('limit on', x[j] == bound); gen = gen - sd_ * lam      # pushes away from the bound
                        tag('balance q', gen / mgs[bi] == 0)
            # ---- speed limits, smoothness
            for bi, B_ in enumerate(bodies):
                dx = X[bi][:, k] - X[bi][:, k - 1]
                if B_['kind'] == 'free':
                    tag('speed obj', opti.bounded(-AB.V_OBJ * h, dx[:3], AB.V_OBJ * h)); tag('speed obj rot', opti.bounded(-AB.W_OBJ * h, dx[3:6], AB.W_OBJ * h))
                else: tag('speed obj', opti.bounded(-AB.V_OBJ * h, dx, AB.V_OBJ * h))
                if k >= 2 and bi > 0: J += W_PATH * AB.W_SMOOTH * ca.sumsqr(X[bi][:, k] - 2 * X[bi][:, k - 1] + X[bi][:, k - 2])
                if B_['kind'] == 'free': J += W_TURN * ca.sumsqr(dx[3:6])   # least rotation (no gratuitous rolling)
            tag('speed base', opti.bounded(-AB.V_BASE * h, BP[:, k] - BP[:, k - 1], AB.V_BASE * h))
            tag('speed base rot', opti.bounded(-AB.V_BROT * h, BR[:, k] - BR[:, k - 1], AB.V_BROT * h)); J += AB.W_BROT * ca.sumsqr(BR[:, k])
            for i in range(Sn): opti.subject_to(opti.bounded(-AB.V_SLOT * h, C[i][:, k] - C[i][:, k - 1], AB.V_SLOT * h))
            if k >= 2:
                J += AB.W_SMOOTH * (ca.sumsqr(BP[:, k] - 2 * BP[:, k - 1] + BP[:, k - 2]) + ca.sumsqr(BR[:, k] - 2 * BR[:, k - 1] + BR[:, k - 2]) + sum(ca.sumsqr(C[i][:, k] - 2 * C[i][:, k - 1] + C[i][:, k - 2]) for i in range(Sn)))
        # ---- goal: the task's weights on the passive bodies' qpos rows (normalized), final knot
        for bi, B_ in enumerate(bodies):
            w = B_['w'] / self.wpos_max
            if B_['kind'] == 'free':
                J += AB.W_GOAL * ca.sumsqr(ca.DM(np.sqrt(w[:3])) * (X[bi][:3, N] - ca.DM(B_['goal'][:3])))
                if w[3:].max() > 0:
                    r_goal = (Rotation.from_quat(np.roll(B_['goal'][3:], -1)) * Rotation.from_matrix(B_['R0']).inv()).as_rotvec()
                    J += AB.W_GOAL * 0.25 * float(w[3:].max()) * ca.sumsqr(X[bi][3:6, N] - ca.DM(r_goal))
            else: J += AB.W_GOAL * ca.sumsqr(ca.DM(np.sqrt(w)) * (X[bi][:, N] - ca.DM(B_['goal'])))
        opti.minimize(J)
        # ---- initial guess
        for k in range(N + 1):
            for bi in range(nb): opti.set_initial(X[bi][:, k], init['paths'][bi][k])
            opti.set_initial(BP[:, k], init['base'][k][0]); opti.set_initial(BR[:, k], init['base'][k][1])
            for i in range(Sn): opti.set_initial(C[i][:, k], init['cores'][k, i])
        for (k, c), v in FE.items(): opti.set_initial(v, [0, 0, mgs[self.envc[c]['bi']] / 3])
        hess = {} if os.environ.get('ABS_HESS', 'exact') == 'exact' else {'hessian_approximation': 'limited-memory'}
        opti.solver('ipopt', {'print_time': 0, **({'expand': True} if os.environ.get('S4_EXPAND', '0') == '1' else {})}, {'max_iter': max_iter, 'print_level': verbose, **hess, 'tol': 1e-5, 'constr_viol_tol': 1e-5, 'mu_strategy': 'adaptive'})
        try: sol = opti.solve(); ok = True
        except RuntimeError: sol = opti.debug; ok = False
        out = dict(ok=ok, status=opti.stats()['return_status'], iters=opti.stats()['iter_count'])
        gv = np.array(sol.value(opti.g)).ravel(); lbg = np.array(sol.value(opti.lbg)).ravel(); ubg = np.array(sol.value(opti.ubg)).ravel()
        viol = np.maximum(lbg - gv, 0) + np.maximum(gv - ubg, 0); worst = {}
        vk = {}
        for name, a, b, kq in self._tags:
            if b > a:
                v_ = float(viol[a:b].max()); worst[name] = max(worst.get(name, 0.0), v_)
                if v_ > 1e-3: vk.setdefault(name, set()).add(kq)
        out['viol_by_group'] = {k_: round(v, 5) for k_, v in worst.items()}; out['viol_knots'] = {k_: sorted(v) for k_, v in vk.items()}
        BPv, BRv = np.array(sol.value(BP)), np.array(sol.value(BR)); Xv = [np.array(sol.value(x)).reshape(x.shape) for x in X]
        cores = np.zeros((N + 1, Sn, 3)); Rbs = []; cb = np.zeros((N + 1, Sn, 3))
        for k in range(N + 1):
            Rb = Rotation.from_rotvec(BRv[:, k]).as_matrix() @ self.B0R; Rbs.append(Rb)
            for i in range(Sn): cb[k, i] = np.array(sol.value(C[i][:, k])).ravel(); cores[k, i] = BPv[:, k] + Rb @ cb[k, i]
        poses = [[self.pose_np(bi, Xv[bi][:, k]) for k in range(N + 1)] for bi in range(nb)]
        out.update(base_rv=BRv.T, base_p=BPv.T, base_R=np.array(Rbs), cores=cores, cores_base=cb, X=[x.T for x in Xv], poses=poses,
                   obj_p=np.array([p for p, _ in poses[0]]), obj_R=np.array([R for _, R in poses[0]]),
                   forces={key: np.array(sol.value(v)).ravel() for key, v in F.items()},
                   f_bb={key: np.array(sol.value(v)).ravel() for key, v in FB.items()})
        return out
