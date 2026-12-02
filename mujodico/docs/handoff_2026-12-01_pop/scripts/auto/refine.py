"""Mode-fixed nonlinear refinement (between sampling and the transfer), built from the MuJoCo model only.

Per knot k (in order; modes = the sampled contact assignment, object pose = the planned path), variables: all robot joints q
and per contact slot a normal force fn and two tangential components ft. The contact point and normal are those of the
actual closest-point pair between the slot geom and the object (mj_geomDistance), so forces act where the robot touches.
Constraints: contact slots at signed distance -DEPTH and their contact normal on the assigned region's side (n . n_region
>= NCOS); free slots >= CLEAR from the object; robot geoms out of the environment; friction pyramid with margin
(|ft| <= mu' fn) and fn >= FN_MIN x weight; on held knots (object off its supports) force + torque balance about the
object's centre of mass. Objective: tangential / normal force ratio (friction margin), small normal forces, stay near the
IK solution and the previous knot. SLSQP with finite-difference gradients.
Returns refined joint knots, contact points (body frame) and world forces per (k, slot).
"""
import numpy as np
import mujoco
from scipy.optimize import minimize
from scene import sdf_world
from kin import slot_core

DEPTH = 0.002
CLEAR = 0.008
NCOS = 0.7
FN_MIN = 0.1
MARGIN = 0.3


def _pair(m, d, g, og):
    """closest pair between slot geom g and the object's geoms: (signed distance, point on object, outward normal)."""
    best = None; ft = np.zeros(6)
    for e in og:
        dist = mujoco.mj_geomDistance(m, d, g, e, 0.1, ft)
        if best is None or dist < best[0]:
            pa, po = ft[:3].copy(), ft[3:].copy(); n = pa - po; nn = np.linalg.norm(n)
            if nn < 1e-9:   # touching / penetrating: normal from the object geom's centre (fallback)
                n = po - d.geom_xpos[e]; nn = np.linalg.norm(n)
            n = n / max(nn, 1e-12) * (1 if dist >= 0 else -1)   # penetrating: the pair comes reversed
            best = (dist, po, n)
    return best


def refine_knot(IKs, S, B, k, cand, obj_pose, x_init, x_prev, held, mu, mg, com_w):
    m, d = IKs.m, IKs.d; o = S.objects[0]; og = o['geoms']; Pn = len(B['R']); Rb = obj_pose[1]
    con = [i for i in range(cand.shape[1]) if cand[k, i] < Pn]; free = [B['slots'][i] for i in range(cand.shape[1]) if cand[k, i] >= Pn]
    nq = len(x_init); nc = len(con); muv = mu / (1 + MARGIN)
    def unpack(z): return z[:nq], z[nq:].reshape(nc, 3) if nc else np.zeros((0, 3))
    cache = {}
    def geo(x):
        key = x.tobytes()
        if key not in cache:
            IKs.set(x, obj_pose); cache.clear()
            cache[key] = [_pair(m, d, B['slots'][i], og) for i in con]
        return cache[key]
    def obj(z):
        x, F = unpack(z); t = 0.0
        for c in range(nc): t += (F[c, 1] ** 2 + F[c, 2] ** 2) / max(F[c, 0], 1e-3) ** 2 + 0.01 * (F[c, 0] / mg) ** 2
        return t + 20 * np.sum((x - x_init) ** 2) + 20 * np.sum((x - x_prev) ** 2)
    def eqs(z):
        x, F = unpack(z); out = []; G = geo(x)
        for c, i in enumerate(con): out.append(100 * (G[c][0] + DEPTH))
        if held and nc:
            fw = np.zeros(3); tw = np.zeros(3)
            for c, i in enumerate(con):
                n = G[c][2]; T1 = np.cross(n, [1.0, 0, 0] if abs(n[0]) < 0.9 else [0, 1.0, 0]); T1 /= np.linalg.norm(T1); T2 = np.cross(n, T1)
                f = -F[c, 0] * n + F[c, 1] * T1 + F[c, 2] * T2; fw += f; tw += np.cross(G[c][1] - com_w, f)
            fw += np.array([0, 0, -mg]); out += list(fw / mg) + list(tw / (mg * 0.05))
        return np.array(out) if out else np.zeros(0)
    def ineqs(z):
        x, F = unpack(z); out = []; G = geo(x)
        for c, i in enumerate(con):
            nreg = Rb @ B['R'][cand[k, i]]['n']; out.append(G[c][2] @ nreg - NCOS)
            out += [F[c, 0] - FN_MIN * mg, muv * F[c, 0] - F[c, 1], muv * F[c, 0] + F[c, 1], muv * F[c, 0] - F[c, 2], muv * F[c, 0] + F[c, 2]]
        IKs.set(x, obj_pose)
        for g in free:
            c_, r = slot_core(m, d, g, 3)
            for p in c_: out.append(min(sdf_world(m, d, e, p) for e in og) - r - CLEAR)
        for g, e in IKs.env_pairs:
            c_, r = slot_core(m, d, g, 3)
            for p in c_: out.append(sdf_world(m, d, e, p) - r)
        return np.array(out)
    F0 = np.tile([mg / max(nc, 1), 0.0, 0.0], (nc, 1))
    z0 = np.r_[x_init, F0.ravel()]
    lo = np.r_[np.where(np.isfinite(IKs.lo), IKs.lo, -10), np.tile([0.0, -10 * mg, -10 * mg], nc)]
    hi = np.r_[np.where(np.isfinite(IKs.hi), IKs.hi, 10), np.tile([10 * mg, 10 * mg, 10 * mg], nc)]
    cons = [dict(type='ineq', fun=ineqs)]
    if nc: cons.append(dict(type='eq', fun=eqs))
    r = minimize(obj, np.clip(z0, lo + 1e-9, hi - 1e-9), method='SLSQP', bounds=list(zip(lo, hi)), constraints=cons,
                 options=dict(maxiter=150, ftol=1e-7))
    x, F = unpack(r.x); G = geo(x); IKs.set(x, obj_pose)
    viol = max([float(np.max(np.abs(eqs(r.x)))) if nc else 0.0] + [float(max(0.0, -np.min(ineqs(r.x))))])
    # breakdown for diagnostics: contact depth, balance (force / torque), contact side, friction / min force, clearance + table
    e = eqs(r.x) if nc else np.zeros(0); iq = ineqs(r.x); parts = {}
    parts['contact'] = float(np.max(np.abs(e[:nc]))) if nc else 0.0
    parts['balance'] = float(np.max(np.abs(e[nc:]))) if len(e) > nc else 0.0
    parts['side'] = float(max([0.0] + [-iq[6 * c] for c in range(nc)]))
    parts['friction'] = float(max([0.0] + [-x for c in range(nc) for x in iq[6 * c + 1:6 * c + 6]]))
    parts['clear'] = float(max(0.0, -np.min(iq[6 * nc:]))) if len(iq) > 6 * nc else 0.0
    refine_knot.last_parts = parts
    pts, fw = {}, {}
    for c, i in enumerate(con):
        n = G[c][2]; T1 = np.cross(n, [1.0, 0, 0] if abs(n[0]) < 0.9 else [0, 1.0, 0]); T1 /= np.linalg.norm(T1); T2 = np.cross(n, T1)
        fw[(k, i)] = -F[c, 0] * n + F[c, 1] * T1 + F[c, 2] * T2
        pts[(k, i)] = (Rb.T @ (G[c][1] - obj_pose[0]), Rb.T @ n)
    return x, pts, fw, viol, bool(r.success)


def refine_plan(IKs, S, B, cand, X, path, mu, held_from):
    """refine every knot with at least one contact; returns X_ref, cps_ref (body frame), forces (world), max violation."""
    o = S.objects[0]; mg = 9.81 * o['mass']; N = cand.shape[0]; Pn = len(B['R'])
    Xr = X.copy(); cps, fws = {}, {}; vmax = 0.0; refine_plan.parts = {}
    for k in range(N):
        if not (cand[k] < Pn).any(): continue
        pos, R = path[k + 1]; com_w = pos + R @ o['com']
        x, pts, fw, viol, ok = refine_knot(IKs, S, B, k, cand, (pos, R), X[k + 1], Xr[k], k >= held_from, mu, mg, com_w)
        Xr[k + 1] = x; cps.update(pts); fws.update(fw); vmax = max(vmax, viol)
        for key, v in refine_knot.last_parts.items(): refine_plan.parts[key] = max(refine_plan.parts.get(key, 0.0), v)
    return Xr, cps, fws, vmax
