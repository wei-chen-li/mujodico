"""A1 (HANDOFF_auto_geometry.md): scene extraction from a MuJoCo model and a task (x_0, x_goal, Q) only.

Nothing here names a robot, an object, a geom or a task family. Output (Scene):
  objects   free bodies whose pose rows carry cost weight; moving = goal pose differs from the start
  robot     bodies moved by actuated joints (actuator -> joint -> body subtree); environment = all other bodies
  slots     robot collision geoms that can collide with an object geom (contype/conaffinity, <exclude>, <pair>)
  patches   per object: surface samples of its collision geoms that some slot can touch (object frame: point, outward
            normal, tangent basis, area, geom)
  supports  per object: surface samples within `tol` of an environment / other-object geom it can collide with, at the start
            pose, with the pair friction (MuJoCo default: max of the two geoms)
  actuators type (position / velocity / motor), gain, control range, joint; joint limits

  python scene.py <TaskName> [seed]      (mujodico venv, from mujodico-main-dev/)
"""
import os, sys
import numpy as np
import mujoco

_G = mujoco.mjtGeom
class G:   # plain-int geom type codes (numpy ints do not compare equal to the pybind enum inside tuples)
    pass
for _n in dir(_G):
    if _n.startswith('mjGEOM_'): setattr(G, _n, int(getattr(_G, _n)))


# ----------------------------------------------------------------------------------------------------------- task loading
def load_task(name, seed=0):
    H = 'mujodico/docs'
    for d in ('handoff_2026-11-23_bench/scripts', 'handoff_2026-11-24_pace/scripts', 'handoff_2026-11-22/scripts',
              'handoff_2026-11-14/followup/scripts', 'handoff_2026-11-25_mech/scripts', 'handoff_2026-11-27_diag/scripts',
              'handoff_2026-11-28_fixes/scripts', 'handoff_2026-11-28_r3/scripts', 'handoff_2026-11-29_local/scripts',
              'handoff_2026-11-29_pace/scripts', 'handoff_2026-11-29_tools/scripts', 'handoff_2026-11-30_allegro/scripts',
              'handoff_2026-12-01_pop/scripts/geo'):
        p = os.path.join(H, d)
        if p not in sys.path: sys.path.insert(0, p)
    import bench_tasks as T
    for mod in ('pace_tasks', 'tool_tasks', 'clean_tasks', 'geo_tasks', 'hard_tasks', 'extra_tasks'):   # S3 hook: + extra_tasks (PushT2d*; registers into benchmark_ippas._EXTRA_TASKS only)
        try: __import__(mod)
        except Exception: pass
    if name in T.TASKS: return T.TASKS[name](seed)
    from mujodico.examples import benchmark_ippas as B
    return B.make_task(name, seed)


# ---------------------------------------------------------------------------------------------------------------- helpers
def quat_mat(q):
    R = np.zeros(9); mujoco.mju_quat2Mat(R, np.asarray(q, float)); return R.reshape(3, 3)


def tangents(n):
    a = np.array([1.0, 0, 0]) if abs(n[0]) < 0.9 else np.array([0, 1.0, 0])
    t1 = np.cross(n, a); t1 /= np.linalg.norm(t1); return np.stack([t1, np.cross(n, t1)], 1)


def fib_sphere(k):
    i = np.arange(k) + 0.5; phi = np.arccos(1 - 2 * i / k); th = np.pi * (1 + 5 ** 0.5) * i
    return np.stack([np.cos(th) * np.sin(phi), np.sin(th) * np.sin(phi), np.cos(phi)], 1)


def sample_geom(m, g, h):
    """surface samples of geom g in its own frame: (points, normals, areas)."""
    t = int(m.geom_type[g]); s = m.geom_size[g]; P, N, A = [], [], []
    if t == G.mjGEOM_SPHERE:
        k = max(6, int(np.ceil(4 * np.pi * s[0] ** 2 / h ** 2))); n = fib_sphere(k)
        return s[0] * n, n, np.full(k, 4 * np.pi * s[0] ** 2 / k)
    if t in (G.mjGEOM_CAPSULE, G.mjGEOM_CYLINDER):
        r, hl = s[0], s[1]; nc = max(8, int(np.ceil(2 * np.pi * r / h))); nz = max(1, int(np.ceil(2 * hl / h)))
        for z in np.linspace(-hl, hl, nz + 1)[:-1] + hl / nz:
            for a in np.arange(nc) * 2 * np.pi / nc:
                n = np.array([np.cos(a), np.sin(a), 0]); P.append(np.array([r * n[0], r * n[1], z])); N.append(n)
                A.append(2 * np.pi * r * 2 * hl / (nc * nz))
        if t == G.mjGEOM_CAPSULE:
            k = max(6, int(np.ceil(4 * np.pi * r ** 2 / h ** 2)))
            for n in fib_sphere(k):
                P.append(r * n + np.array([0, 0, hl if n[2] >= 0 else -hl])); N.append(n); A.append(4 * np.pi * r ** 2 / k)
        else:
            for zc in (hl, -hl):
                for x in np.arange(-r, r + 1e-12, h):
                    for y in np.arange(-r, r + 1e-12, h):
                        if x * x + y * y <= r * r: P.append(np.array([x, y, zc])); N.append(np.array([0, 0, np.sign(zc)])); A.append(h * h)
        return np.array(P), np.array(N), np.array(A)
    if t == G.mjGEOM_BOX:
        for ax in range(3):
            for sg in (-1, 1):
                u, v = [i for i in range(3) if i != ax]
                nu, nv = max(1, int(np.ceil(2 * s[u] / h))), max(1, int(np.ceil(2 * s[v] / h)))
                for a in (np.arange(nu) + 0.5) / nu * 2 * s[u] - s[u]:
                    for b in (np.arange(nv) + 0.5) / nv * 2 * s[v] - s[v]:
                        p = np.zeros(3); p[ax] = sg * s[ax]; p[u] = a; p[v] = b; n = np.zeros(3); n[ax] = sg
                        P.append(p); N.append(n); A.append(4 * s[u] * s[v] / (nu * nv))
        return np.array(P), np.array(N), np.array(A)
    if t == G.mjGEOM_ELLIPSOID:
        k = max(12, int(np.ceil(4 * np.pi * np.mean(s[:3]) ** 2 / h ** 2))); u = fib_sphere(k); p = u * s[:3]
        n = p / s[:3] ** 2; n /= np.linalg.norm(n, axis=1, keepdims=True); return p, n, np.full(k, 4 * np.pi * np.mean(s[:3]) ** 2 / k)
    if t == G.mjGEOM_MESH:
        mid = m.geom_dataid[g]; v0, nv = m.mesh_vertadr[mid], m.mesh_vertnum[mid]; f0, nf = m.mesh_faceadr[mid], m.mesh_facenum[mid]
        V = m.mesh_vert[v0:v0 + nv]; F = m.mesh_face[f0:f0 + nf]
        for f in F:
            a, b, c = V[f[0]], V[f[1]], V[f[2]]; cr = np.cross(b - a, c - a); ar = 0.5 * np.linalg.norm(cr)
            if ar < 1e-12: continue
            P.append((a + b + c) / 3); N.append(cr / (2 * ar)); A.append(ar)
        return np.array(P), np.array(N), np.array(A)
    return np.zeros((0, 3)), np.zeros((0, 3)), np.zeros(0)


def sdf_world(m, d, g, p):
    """signed distance from world point p to geom g (plane, box, sphere, capsule, cylinder, ellipsoid approx)."""
    R = d.geom_xmat[g].reshape(3, 3); q = R.T @ (np.asarray(p) - d.geom_xpos[g]); s = m.geom_size[g]; t = int(m.geom_type[g])
    if t == G.mjGEOM_PLANE: return q[2]
    if t == G.mjGEOM_BOX:
        e = np.abs(q) - s[:3]; return np.linalg.norm(np.maximum(e, 0)) + min(e.max(), 0)
    if t == G.mjGEOM_SPHERE: return np.linalg.norm(q) - s[0]
    if t == G.mjGEOM_CAPSULE: return np.linalg.norm(q - np.array([0, 0, np.clip(q[2], -s[1], s[1])])) - s[0]
    if t == G.mjGEOM_CYLINDER:
        dr = np.hypot(q[0], q[1]) - s[0]; dz = abs(q[2]) - s[1]
        return np.hypot(max(dr, 0), max(dz, 0)) + min(max(dr, dz), 0)
    if t == G.mjGEOM_ELLIPSOID: return (np.linalg.norm(q / s[:3]) - 1) * s[:3].min()
    return np.inf


# ------------------------------------------------------------------------------------------------------------- the scene
class Scene:
    def __init__(self, task, h=0.006, tol=0.0005):
        m = task.model; self.m = m; self.task = task; d = mujoco.MjData(m); self.d = d
        x0 = np.asarray(task.x_0, float); xg = np.asarray(task.x_goal, float); Q = np.asarray(task.Q, float)
        Qd = np.diag(Q) if Q.ndim == 2 else Q
        d.qpos[:] = x0[:m.nq]; mujoco.mj_forward(m, d)
        # objects: free bodies with cost weight on their pose rows
        self.objects = []
        for j in range(m.njnt):
            if m.jnt_type[j] != mujoco.mjtJoint.mjJNT_FREE: continue
            a = m.jnt_qposadr[j]
            if Qd[a:a + 7].max() <= 0: continue
            b = m.jnt_bodyid[j]
            self.objects.append(dict(body=b, name=m.body(b).name, qadr=a, moving=bool(np.abs(xg[a:a + 7] - x0[a:a + 7]).max() > 1e-6),
                                     mass=float(m.body_subtreemass[b]), com=np.array(m.body_ipos[b]),
                                     start=x0[a:a + 7].copy(), goal=xg[a:a + 7].copy()))
        obj_bodies = {o['body'] for o in self.objects}
        # robot: subtrees of bodies moved by actuated joints
        act_bodies = {m.jnt_bodyid[m.actuator_trnid[i, 0]] for i in range(m.nu) if m.actuator_trntype[i] == mujoco.mjtTrn.mjTRN_JOINT}
        self.robot = {b for b in range(m.nbody) if any(self._is_desc(b, r) for r in act_bodies)}
        self.env = {b for b in range(m.nbody) if b not in self.robot and b not in obj_bodies}
        # collision geometry classes
        geoms_of = lambda bodies: [g for g in range(m.ngeom) if m.geom_bodyid[g] in bodies and (m.geom_contype[g] or m.geom_conaffinity[g])]
        self.robot_geoms = geoms_of(self.robot); self.env_geoms = geoms_of(self.env)
        excl = {(int(m.exclude_signature[i]) >> 16, int(m.exclude_signature[i]) & 0xFFFF) for i in range(m.nexclude)}
        pairs = {tuple(sorted((int(m.pair_geom1[i]), int(m.pair_geom2[i])))) for i in range(m.npair)}
        def can(g1, g2):
            if tuple(sorted((g1, g2))) in pairs: return True
            b1, b2 = m.geom_bodyid[g1], m.geom_bodyid[g2]
            if (b1, b2) in excl or (b2, b1) in excl: return False
            return bool((m.geom_contype[g1] & m.geom_conaffinity[g2]) or (m.geom_contype[g2] & m.geom_conaffinity[g1]))
        self.can = can
        # per object: slots, patches, supports
        for o in self.objects:
            og = geoms_of({o['body']}); o['geoms'] = og
            o['slots'] = sorted({r for r in self.robot_geoms for g in og if can(r, g)})
            others = self.env_geoms + [g for o2 in self.objects if o2 is not o for g in geoms_of({o2['body']})]
            Rb = d.xmat[o['body']].reshape(3, 3); pb = d.xpos[o['body']]
            P, Nn, A, GG, SL = [], [], [], [], []
            sup = []
            for g in og:
                touch = [r for r in o['slots'] if can(r, g)]
                envc = [e for e in others if can(g, e)]
                if not touch and not envc: continue
                p, n, a = sample_geom(m, g, h)
                Rg = quat_mat(m.geom_quat[g]); pg = m.geom_pos[g]
                pB = p @ Rg.T + pg; nB = n @ Rg.T            # body frame
                if touch:
                    P.append(pB); Nn.append(nB); A.append(a); GG += [g] * len(p); SL += [touch] * len(p)
                for e in envc:                                # support candidates: gap of every sample to the other geom at the start
                    mu = float(max(m.geom_friction[g][0], m.geom_friction[e][0]))
                    for pi, ni, ai in zip(pB, nB, a):
                        gap = sdf_world(m, d, e, pb + Rb @ pi)
                        sup.append(dict(p=pi, n_obj=ni, geom=g, other=e, other_name=m.geom(e).name, mu=mu, area=ai, gap=float(gap)))
                    ft = np.zeros(6); dist = mujoco.mj_geomDistance(m, d, g, e, 0.05, ft)   # exact closest point (curved geoms)
                    if dist < 0.05:
                        pw = ft[:3]; pi = Rb.T @ (pw - pb); nw = ft[:3] - ft[3:6]; nn = np.linalg.norm(nw)
                        ni = Rb.T @ (nw / nn) if nn > 1e-9 else Rb.T @ np.array([0, 0, -1.0])
                        sup.append(dict(p=pi, n_obj=ni, geom=g, other=e, other_name=m.geom(e).name, mu=mu, area=0.0, gap=float(dist)))
            if P and sum(len(x) for x in P):
                P = np.concatenate(P); Nn = np.concatenate(Nn); A = np.concatenate(A)
                o['patches'] = dict(p=P, n=Nn, T=np.stack([tangents(v) for v in Nn]), area=A, geom=np.array(GG), slots=SL)
            else:
                o['patches'] = dict(p=np.zeros((0, 3)), n=np.zeros((0, 3)), T=np.zeros((0, 3, 2)), area=np.zeros(0), geom=np.zeros(0, int), slots=[])
            gmin = min([x['gap'] for x in sup], default=np.inf)   # resting set: within tol of the object's smallest gap (starts may hover ~1 mm)
            o['supports'] = self._merge_supports([x for x in sup if gmin < 0.003 and x['gap'] <= gmin + tol], h)
            o['support_pairs'] = sorted({(g, e) for g in og for e in others if can(g, e)})   # resolved per step along the path (A3 / A4)
        # actuators and joints
        self.actuators = []
        for i in range(m.nu):
            j = m.actuator_trnid[i, 0]; bp = m.actuator_biasprm[i]; gp = m.actuator_gainprm[i]
            kind = 'position' if bp[1] < 0 else ('velocity' if bp[2] < 0 else 'motor')
            self.actuators.append(dict(name=m.actuator(i).name, joint=m.joint(j).name, jid=int(j), kind=kind, gain=float(gp[0]),
                                       kv=float(-bp[2]), ctrl=np.array(m.actuator_ctrlrange[i]), qadr=int(m.jnt_qposadr[j]),
                                       dadr=int(m.jnt_dofadr[j]), limited=bool(m.jnt_limited[j]), range=np.array(m.jnt_range[j])))

    def joint_cmd_range(self, j):
        """commandable range of joint j: its joint range intersected with the target range of the position servo driving it
        (ctrlrange + task u_offset, gear 1). (-inf, inf) where unlimited. Used by the IK and the kinematic sampling (ACT_RANGE)."""
        m = self.m; lo = m.jnt_range[j, 0] if m.jnt_limited[j] else -np.inf; hi = m.jnt_range[j, 1] if m.jnt_limited[j] else np.inf
        if os.environ.get('ACT_RANGE', '0') != '1': return lo, hi
        off = np.asarray(getattr(self.task, 'u_offset', np.zeros(m.nu)), float)
        for i, a in enumerate(self.actuators):
            if a['jid'] == j and a['kind'] == 'position' and m.actuator_ctrllimited[i] and abs(m.actuator_gear[i, 0] - 1) < 1e-9:
                lo = max(lo, a['ctrl'][0] + off[i]); hi = min(hi, a['ctrl'][1] + off[i])
        return lo, hi

    def _is_desc(self, b, root):
        while b != 0:
            if b == root: return True
            b = self.m.body_parentid[b]
        return root == 0

    @staticmethod
    def _merge_supports(sup, h):
        """cluster support samples (same geom pair) at spacing 2h: one representative point per cluster."""
        out = []
        for s in sup:
            if any(o['geom'] == s['geom'] and o['other'] == s['other'] and np.linalg.norm(o['p'] - s['p']) < 2 * h for o in out): continue
            out.append(s)
        return out

    def summary(self):
        m = self.m; L = []
        L.append(f'objects: ' + ', '.join(f"{o['name']} (moving={o['moving']}, mass {o['mass']:.3f} kg)" for o in self.objects))
        L.append(f'robot bodies {len(self.robot)}, robot collision geoms {len(self.robot_geoms)}, environment collision geoms {len(self.env_geoms)}')
        for o in self.objects:
            sl = o['slots']; pt = o['patches']
            L.append(f"[{o['name']}] slots {len(sl)}: " + ', '.join(f'{m.geom(g).name or g}({m.body(m.geom_bodyid[g]).name})' for g in sl))
            gs = sorted(set(pt['geom'].tolist()))
            L.append(f"[{o['name']}] patches {len(pt['p'])} on geoms " + ', '.join(f"{m.geom(g).name or g}:{int((pt['geom'] == g).sum())}" for g in gs))
            by = {}
            for s in o['supports']: by.setdefault((m.geom(s['geom']).name, s['other_name'], round(s['mu'], 2)), []).append(s['p'])
            for (a, b, mu), ps in by.items():
                ps = np.array(ps)
                L.append(f"[{o['name']}] supports {a} on {b}: {len(ps)} pts, mu {mu}, z {ps[:, 2].min():+.4f}..{ps[:, 2].max():+.4f}, "
                         f"x {ps[:, 0].min():+.3f}..{ps[:, 0].max():+.3f}, y {ps[:, 1].min():+.3f}..{ps[:, 1].max():+.3f} (body frame)")
        kinds = {}
        for a in self.actuators: kinds.setdefault((a['kind'], round(a['gain'], 2)), []).append(a['name'])
        L.append('actuators: ' + '; '.join(f'{k}[{g}] x{len(v)}' for (k, g), v in kinds.items()))
        return '\n'.join(L)


if __name__ == '__main__':
    os.environ.setdefault('JAX_PLATFORMS', 'cpu')
    for name in sys.argv[1:] or ['GripperCubeLift']:
        nm, _, sd = name.partition(':')
        t = load_task(nm, int(sd or 0)); S = Scene(t)
        print(f'===== {nm}'); print(S.summary())
