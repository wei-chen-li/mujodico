"""per-slot force capacity from actuator strength over kinematic samples (diagnostic + LP / abstract-model bound).
capacity of slot g at configuration q in direction u: max f s.t. |J_c(q)^T u f| <= tau_c(q) for every joint c in the slot's
own chain (joints not shared by all slots), with tau_c = min(force limit, gain x distance to the commandable bound) for
position servos (a position servo cannot push past its target range)."""
import numpy as np, mujoco


def tau_avail(S, q):
    m = S.m; out = {}
    for i, a in enumerate(S.actuators):
        j = a['jid']; fl = np.abs(m.actuator_forcerange[i]).max() if m.actuator_forcelimited[i] else np.inf
        if a['kind'] == 'position':
            lo, hi = S.joint_cmd_range(j); qj = q[m.jnt_qposadr[j]]
            out[j] = (min(fl, a['gain'] * max(hi - qj, 0.0)), min(fl, a['gain'] * max(qj - lo, 0.0)))   # (+dir, -dir)
        else: out[j] = (fl, fl)
    return out


def slot_caps(S, K_, slots, n=300, seed=0):
    """median / p10 over samples of the worst-direction capacity per slot (N)."""
    m = S.m; d = mujoco.MjData(m); rng = np.random.default_rng(seed); q0 = np.array(S.task.x_0[:m.nq], float)
    chains = {g: [j for j in K_.joints if _anc(m, m.jnt_bodyid[j], m.geom_bodyid[g])] for g in slots}
    shared = set.intersection(*[set(c) for c in chains.values()])
    caps = {g: [] for g in slots}
    lo = np.array([max(S.joint_cmd_range(j)[0], -np.pi) for j in K_.joints]); hi = np.array([min(S.joint_cmd_range(j)[1], np.pi) for j in K_.joints])
    for _ in range(n):
        q = q0.copy()
        for j, a, b in zip(K_.joints, lo, hi): q[m.jnt_qposadr[j]] = rng.uniform(a, b)
        d.qpos[:] = q; mujoco.mj_kinematics(m, d); mujoco.mj_comPos(m, d); ta = tau_avail(S, q)
        for g in slots:
            jp = np.zeros((3, m.nv)); mujoco.mj_jac(m, d, jp, None, d.geom_xpos[g], m.geom_bodyid[g])
            own = [j for j in chains[g] if j not in shared and j in ta]
            if not own: caps[g].append(np.inf); continue
            # worst direction: f <= tau_c / |J_c . u| for all c; worst over u bounded by min_c tau_c / |J_c|
            caps[g].append(min(min(ta[j]) / max(np.linalg.norm(jp[:, m.jnt_dofadr[j]]), 1e-9) for j in own))
    return {g: (float(np.median(v)), float(np.percentile(v, 10))) for g, v in caps.items()}


def _anc(m, b, child):
    while child != 0:
        if child == b: return True
        child = m.body_parentid[child]
    return b == 0
