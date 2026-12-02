"""A2 (HANDOFF_auto_geometry.md): kinematic sampling of the robot from the MuJoCo model only.

Squeeze capacity (added after the distance-only test could not tell thumb-finger from finger-finger on the Allegro): at a
sampled configuration, two slots squeezing with force lam along the line between their cores need joint torques
tau = lam (J_i - J_j)^T u (the floating base cancels); the largest lam within the actuator torque bounds (forcerange if
limited, else gain x control span for position servos / gain x control bound otherwise) is the pair's squeeze capacity.

Random configurations of every robot joint within its limits (unlimited hinges: +-pi). Per slot geom: its core (sphere ->
centre; capsule / cylinder -> axis segment; other -> centre) and radius. Per slot pair: the range [dmin, dmax] of the distance
between their cores over all samples (independent of the floating base). Two slots can sit on object patches a and b at
the same time only if the cores they would need, c = p + r n (patch point + slot radius x outward normal), are dmin..dmax
apart: a necessary condition, used as LP exclusions (A4) and checked exactly by IK later (A5).

  python kin.py <TaskName> [n_samples]     -> HA2 table: slot pairs ranked by opposite-facing patch pairs they can take
"""
import os, sys
import numpy as np
import mujoco
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from scene import Scene, load_task, G


def slot_core(m, d, g, npts=5):
    """world points along the slot's core and its radius."""
    t = int(m.geom_type[g]); c = d.geom_xpos[g]; R = d.geom_xmat[g].reshape(3, 3); s = m.geom_size[g]
    if t in (G.mjGEOM_CAPSULE, G.mjGEOM_CYLINDER):
        return c[None] + np.linspace(-s[1], s[1], npts)[:, None] * R[:, 2][None], float(s[0])
    if t == G.mjGEOM_SPHERE: return c[None].copy(), float(s[0])
    if t == G.mjGEOM_BOX: return c[None].copy(), float(s[:3].min())
    return c[None].copy(), float(m.geom_rbound[g])


class Kin:
    def __init__(self, S, n=4000, seed=0):
        m = S.m; d = mujoco.MjData(m); rng = np.random.default_rng(seed)
        self.joints = sorted({j for j in range(m.njnt) if m.jnt_bodyid[j] in S.robot and m.jnt_type[j] in (2, 3)})   # slide, hinge
        lo = np.array([max(S.joint_cmd_range(j)[0], -np.pi) for j in self.joints])
        hi = np.array([min(S.joint_cmd_range(j)[1], np.pi) for j in self.joints])
        self.slots = sorted({g for o in S.objects for g in o['slots']})
        q0 = np.array(S.task.x_0[:m.nq], float)
        Dmin = np.full((len(self.slots),) * 2, np.inf); Dmax = np.zeros_like(Dmin)
        self.radius = {}
        # actuator torque bound per dof (from the model)
        tmax = np.full(m.nv, 0.0)
        for i in range(m.nu):
            j = m.actuator_trnid[i, 0]; gear = abs(m.actuator_gear[i, 0]) or 1.0
            if m.actuator_forcelimited[i]: f = np.abs(m.actuator_forcerange[i]).max()
            else:
                span = m.actuator_ctrlrange[i, 1] - m.actuator_ctrlrange[i, 0] if m.actuator_ctrllimited[i] else 1.0
                f = abs(m.actuator_gainprm[i, 0]) * (span if m.actuator_biasprm[i, 1] < 0 else max(np.abs(m.actuator_ctrlrange[i])))
            tmax[m.jnt_dofadr[j]] = f * gear
        self.tmax = tmax
        self.samples = []   # per config: dict pair -> (core distance at closest points, squeeze capacity)
        for k in range(n):
            q = q0.copy()
            for j, a, b in zip(self.joints, lo, hi): q[m.jnt_qposadr[j]] = rng.uniform(a, b)
            d.qpos[:] = q; mujoco.mj_kinematics(m, d)
            cores = []
            for g in self.slots:
                c, r = slot_core(m, d, g); cores.append(c); self.radius[g] = r
            mujoco.mj_comPos(m, d); Jc = {}
            for g, c in zip(self.slots, cores):
                pc = c[len(c) // 2]; jp = np.zeros((3, m.nv)); mujoco.mj_jac(m, d, jp, None, pc, m.geom_bodyid[g]); Jc[g] = (pc, jp)
            rec = {}
            for i in range(len(self.slots)):
                for j in range(i + 1, len(self.slots)):
                    D = np.linalg.norm(cores[i][:, None] - cores[j][None], axis=-1)
                    Dmin[i, j] = Dmin[j, i] = min(Dmin[i, j], D.min()); Dmax[i, j] = Dmax[j, i] = max(Dmax[i, j], D.max())
                    (pi, Ji), (pj, Jj) = Jc[self.slots[i]], Jc[self.slots[j]]; u = pj - pi; dd = np.linalg.norm(u)
                    if dd < 1e-6: continue
                    tau = np.abs((Ji - Jj).T @ (u / dd)); nz = tau > 1e-9
                    lam = float(np.min(np.where(nz, self.tmax / np.where(nz, tau, 1), np.inf))) if nz.any() else np.inf
                    rec[(self.slots[i], self.slots[j])] = (float(dd), lam)
            self.samples.append(rec)
        self.Dmin, self.Dmax = Dmin, Dmax; self.idx = {g: i for i, g in enumerate(self.slots)}

    def compatible(self, gi, gj, ci, cj, eps=0.002):
        i, j = self.idx[gi], self.idx[gj]; dd = np.linalg.norm(np.asarray(ci) - np.asarray(cj))
        return self.Dmin[i, j] - eps <= dd <= self.Dmax[i, j] + eps


def squeeze_at(K, gi, gj, width, tol=0.005):
    """best squeeze capacity of slots (gi, gj) over samples whose core distance is within tol of `width`."""
    key = (gi, gj) if (gi, gj) in K.samples[0] else (gj, gi); best = 0.0; n = 0
    for rec in K.samples:
        dd, lam = rec.get(key, (np.inf, 0.0))
        if abs(dd - width) <= tol: best = max(best, lam if np.isfinite(lam) else 0.0); n += 1
    return best, n


def clear_of_env(S, obj=0, r=None):
    """per patch: True if a slot core of radius r placed at p + r n (object at its start pose) is outside every environment
    geom and every other object (the table blocks contacts under a resting object)."""
    from scene import sdf_world
    m, d = S.m, S.d; o = S.objects[obj]; P = o['patches']
    rr = r if r is not None else min(K_radius_guess(S, o), 0.02)
    Rb = d.xmat[o['body']].reshape(3, 3); pb = d.xpos[o['body']]
    others = S.env_geoms + [g for o2 in S.objects if o2 is not o for g in o2['geoms']]
    out = np.ones(len(P['p']), bool)
    for k, (p, n) in enumerate(zip(P['p'], P['n'])):
        w = pb + Rb @ (p + rr * n)
        if any(sdf_world(m, d, e, w) < rr - 1e-4 for e in others): out[k] = False
    return out


def K_radius_guess(S, o):
    from kin import slot_core
    return float(np.median([slot_core(S.m, S.d, g)[1] for g in o['slots']]))


def ha2(S, K, obj=0, cos_opp=-0.9, max_pairs=4000, seed=0):
    """per slot pair: how many opposite-facing patch pairs (n_a . n_b < cos_opp) of the object they can occupy together."""
    m = S.m; o = S.objects[obj]; P = o['patches']; rng = np.random.default_rng(seed)
    n = len(P['p']); A = rng.integers(0, n, max_pairs * 20); B = rng.integers(0, n, max_pairs * 20)
    # antipodal: opposite normals AND the chord between the points runs along them; both slot cores outside the environment
    def ok(a, b):
        if a == b or P['n'][a] @ P['n'][b] >= cos_opp: return False
        ch = P['p'][b] - P['p'][a]; L = np.linalg.norm(ch)
        return L > 1e-6 and np.linalg.norm(ch / L + P['n'][a]) < 0.2
    free = clear_of_env(S, obj)
    keep = [(a, b) for a, b in zip(A, B) if ok(a, b) and free[a] and free[b]][:max_pairs]
    rows = []
    for x in range(len(o['slots'])):
        for y in range(x + 1, len(o['slots'])):
            gi, gj = o['slots'][x], o['slots'][y]; ri, rj = K.radius[gi], K.radius[gj]; c = 0
            for a, b in keep:
                if gi in P['slots'][a] and gj in P['slots'][b] and \
                   K.compatible(gi, gj, P['p'][a] + ri * P['n'][a], P['p'][b] + rj * P['n'][b]): c += 1
            name = lambda g: f'{m.geom(g).name or g}({m.body(m.geom_bodyid[g]).name})'
            w = np.median([np.linalg.norm(P['p'][a] + ri * P['n'][a] - P['p'][b] - rj * P['n'][b]) for a, b in keep])
            lam, ns = squeeze_at(K, gi, gj, w)
            rows.append((lam, c / max(len(keep), 1), name(gi), name(gj), w, ns))
    return sorted(rows, reverse=True), len(keep)


if __name__ == '__main__':
    os.environ.setdefault('JAX_PLATFORMS', 'cpu')
    name = sys.argv[1]; n = int(sys.argv[2]) if len(sys.argv) > 2 else 4000
    nm, _, sd = name.partition(':'); t = load_task(nm, int(sd or 0)); S = Scene(t); K = Kin(S, n)
    rows, npairs = ha2(S, K)
    free = clear_of_env(S)
    print(f'===== {nm}: {len(K.joints)} robot joints sampled x {n}; patches clear of the environment {free.sum()}/{len(free)}; {npairs} antipodal patch pairs')
    mg = 9.81 * S.objects[0]['mass']
    print(f'  squeeze capacity at the object width (N; weight of the object {mg:.2f} N) | fraction of opposite patch pairs reachable')
    for lam, frac, a, b, w, ns in rows:
        print(f'  {lam:8.2f} N  {frac:5.2f}  {a:22s} {b:22s}  width {1e3 * w:5.1f} mm ({ns} samples at that width)')
