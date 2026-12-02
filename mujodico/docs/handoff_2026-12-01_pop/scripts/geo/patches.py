"""PATCH (HANDOFF_geometry_scaling.md 2.2): patch list of an object from its MuJoCo model (mujodico venv).

A patch = small planar piece of the object surface in the BODY frame: centre c (on the surface inflated by the slot
radius), outward normal n, tangents t1, t2 with extents [lo, hi] each, the geom it came from and a parent index
(coarse level). Shapes:
  box      one patch per face (exact), optional grid subdivision (grid=g: g x g cells per face)
  sphere / capsule / cylinder   planar patches at sampled surface points; half-width from a chord-error bound
           (w = sqrt(2 R chord)); cap on the total count
  mesh     facets of the convex hull of the mesh vertices, merged by normal (angle tolerance)
Slot geometry: radius r (inflation) and optional extent vector e (a second sphere at reference + e, e.g. the two pad
spheres 20 mm apart): on faces parallel to e the tangent range of the reference point shrinks by e.
Accessibility at an object pose: the slot sphere on the patch (centre c + 0 in the inflated frame) must clear the floor
and every other non-robot collision geom (analytic SDF of primitive geoms).
Adjacency: shortest distance between inflated patch centres over the k-nearest-neighbour graph whose segments clear the
(un-inflated) object; reach distance from a point likewise.

  python patches.py --task GripperCubeLiftAligned --body cubeA --r 0.006 --e 0,0,0.02 --out results/geo/patch_cube.npz [--check-m1a]
"""
import os, sys, json, argparse
import numpy as np


def quat_mat(q):
    w, x, y, z = q
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
                     [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
                     [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]])


def _frame(n):
    n = n / np.linalg.norm(n); a = np.array([1., 0, 0]) if abs(n[0]) < 0.9 else np.array([0., 1, 0])
    t1 = np.cross(n, a); t1 /= np.linalg.norm(t1); return t1, np.cross(n, t1)


def box_patches(size, grid=1):
    out = []
    for ax in range(3):
        for sg in (1., -1.):
            n = np.zeros(3); n[ax] = sg
            o = [i for i in range(3) if i != ax]
            t1 = np.zeros(3); t1[o[0]] = 1.; t2 = np.zeros(3); t2[o[1]] = 1.
            e1 = np.linspace(-size[o[0]], size[o[0]], grid + 1); e2 = np.linspace(-size[o[1]], size[o[1]], grid + 1)
            for a_ in range(grid):
                for b_ in range(grid):
                    out.append(dict(c=n * size[ax], n=n, t1=t1, t2=t2, lo1=e1[a_], hi1=e1[a_ + 1], lo2=e2[b_], hi2=e2[b_ + 1],
                                    name=f"{'+' if sg > 0 else '-'}{'xyz'[ax]}" + (f'.{a_}{b_}' if grid > 1 else ''), face=f"{'+' if sg > 0 else '-'}{'xyz'[ax]}"))
    return out


def round_patches(kind, R, HL=0.0, chord=1e-3, cap=48):
    """sphere (HL = 0), capsule (cylinder half-length HL + hemispherical caps) or cylinder (flat caps)."""
    w = np.sqrt(2 * R * chord); out = []
    n_th = max(4, int(np.ceil(np.pi * R / w)))
    if kind in ('capsule', 'cylinder') and HL > 0:
        n_z = max(1, int(np.ceil(HL / w)))
        ez = np.linspace(-HL, HL, n_z + 1)
        for i in range(n_th):
            th = 2 * np.pi * (i + 0.5) / n_th; n = np.array([np.cos(th), np.sin(th), 0.])
            t1 = np.array([-np.sin(th), np.cos(th), 0.]); t2 = np.array([0., 0., 1.])
            hw = R * np.sin(np.pi / n_th)
            for j in range(n_z):
                zc = 0.5 * (ez[j] + ez[j + 1])
                out.append(dict(c=R * n + zc * t2, n=n, t1=t1, t2=t2, lo1=-hw, hi1=hw, lo2=ez[j] - zc, hi2=ez[j + 1] - zc,
                                name=f'side{i}.{j}', face='side'))
    if kind == 'cylinder':
        for sg in (1., -1.):
            n = np.array([0, 0, sg]); t1, t2 = np.eye(3)[0], np.eye(3)[1]
            out.append(dict(c=n * HL, n=n, t1=t1, t2=t2, lo1=-R, hi1=R, lo2=-R, hi2=R, name=f"cap{'+' if sg > 0 else '-'}", face='cap'))
    else:
        # hemispheres (or the whole sphere): latitude rings of patches
        n_ph = max(2, int(np.ceil(0.5 * np.pi * R / w)))
        for sg in (1., -1.):
            for j in range(n_ph):
                ph = 0.5 * np.pi * (j + 0.5) / n_ph       # polar angle from the pole
                ring = max(1, int(np.ceil(2 * np.pi * R * np.sin(ph) / (2 * w))))
                for i in range(ring):
                    th = 2 * np.pi * (i + 0.5) / ring
                    n = np.array([np.sin(ph) * np.cos(th), np.sin(ph) * np.sin(th), sg * np.cos(ph)])
                    t1, t2 = _frame(n)
                    out.append(dict(c=R * n + np.array([0, 0, sg * HL]), n=n, t1=t1, t2=t2, lo1=-w, hi1=w, lo2=-w, hi2=w,
                                    name=f"cap{'+' if sg > 0 else '-'}{j}.{i}", face='cap'))
    if len(out) > cap:   # coarsen: keep an even subsample (logged by the caller)
        idx = np.linspace(0, len(out) - 1, cap).round().astype(int); out = [out[i] for i in sorted(set(idx))]
    return out


def mesh_patches(V, ang_tol=5.0):
    from scipy.spatial import ConvexHull
    H = ConvexHull(V); out = []; used = np.zeros(len(H.simplices), bool)
    eqs = H.equations
    for i in range(len(H.simplices)):
        if used[i]: continue
        grp = [j for j in range(len(H.simplices)) if not used[j] and np.dot(eqs[i, :3], eqs[j, :3]) > np.cos(np.radians(ang_tol))
               and abs(eqs[i, 3] - eqs[j, 3]) < 1e-6]
        used[grp] = True
        n = eqs[i, :3] / np.linalg.norm(eqs[i, :3]); P = V[np.unique(H.simplices[grp].ravel())]
        t1, t2 = _frame(n); c = P.mean(0); c = c - n * (np.dot(c, n) + eqs[i, 3])
        a = (P - c) @ t1; b = (P - c) @ t2
        out.append(dict(c=c, n=n, t1=t1, t2=t2, lo1=a.min(), hi1=a.max(), lo2=b.min(), hi2=b.max(), name=f'f{i}', face=f'f{i}'))
    return out


def geom_patches(m, g, grid=1, chord=1e-3, cap=48):
    import mujoco
    t = m.geom_type[g]; s = m.geom_size[g]
    if t == mujoco.mjtGeom.mjGEOM_BOX: P = box_patches(s, grid)
    elif t == mujoco.mjtGeom.mjGEOM_SPHERE: P = round_patches('sphere', s[0], 0.0, chord, cap)
    elif t == mujoco.mjtGeom.mjGEOM_CAPSULE: P = round_patches('capsule', s[0], s[1], chord, cap)
    elif t == mujoco.mjtGeom.mjGEOM_CYLINDER: P = round_patches('cylinder', s[0], s[1], chord, cap)
    elif t == mujoco.mjtGeom.mjGEOM_MESH:
        mid = m.geom_dataid[g]; a = m.mesh_vertadr[mid]; nv = m.mesh_vertnum[mid]
        P = mesh_patches(np.array(m.mesh_vert[a:a + nv], float))
    else: raise ValueError(f'geom type {t}')
    R = quat_mat(m.geom_quat[g]); p = np.array(m.geom_pos[g])
    for q in P:
        for k in ('n', 't1', 't2'): q[k] = R @ q[k]
        q['c'] = R @ q['c'] + p; q['geom'] = int(g)
    return P


def body_patches(m, body, r=0.006, e=None, grid=1, chord=1e-3, cap=48, min_size=0.005):
    """patch list of every collision geom of the body larger than min_size (corner / foot spheres are supports)."""
    import mujoco
    b = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, body); P = []
    for g in range(m.ngeom):
        if m.geom_bodyid[g] != b or (m.geom_contype[g] == 0 and m.geom_conaffinity[g] == 0): continue
        if max(m.geom_size[g]) < min_size: continue
        P += geom_patches(m, g, grid, chord, cap)
    e = np.zeros(3) if e is None else np.asarray(e, float)
    for j, q in enumerate(P):
        q['c'] = q['c'] + r * q['n']; q['off'] = float(np.dot(q['c'], q['n']))
        for t in (1, 2):   # slot extent along a tangent shrinks the admissible range of the reference point
            et = float(np.dot(e, q[f't{t}']))
            if abs(np.dot(e, q['n'])) < 1e-9 and abs(et) > 0:
                q[f'hi{t}'] -= max(0.0, et); q[f'lo{t}'] -= min(0.0, et)
        q['parent'] = j
    return P


def sdf_geom(m, d, g, p):
    """signed distance from world point p to primitive geom g (approximate for mesh: its AABB)."""
    import mujoco
    R = np.array(d.geom_xmat[g]).reshape(3, 3); x = R.T @ (np.asarray(p) - d.geom_xpos[g]); s = m.geom_size[g]; t = m.geom_type[g]
    if t == mujoco.mjtGeom.mjGEOM_PLANE: return x[2]
    if t == mujoco.mjtGeom.mjGEOM_SPHERE: return np.linalg.norm(x) - s[0]
    if t == mujoco.mjtGeom.mjGEOM_CAPSULE: return np.linalg.norm(x - np.array([0, 0, np.clip(x[2], -s[1], s[1])])) - s[0]
    if t == mujoco.mjtGeom.mjGEOM_CYLINDER:
        dr = np.hypot(x[0], x[1]) - s[0]; dz = abs(x[2]) - s[1]
        return min(max(dr, dz), 0) + np.hypot(max(dr, 0), max(dz, 0))
    if t in (mujoco.mjtGeom.mjGEOM_BOX, mujoco.mjtGeom.mjGEOM_MESH):
        if t == mujoco.mjtGeom.mjGEOM_MESH: s = m.geom_aabb[g][3:]
        q = np.abs(x) - s[:3]; return np.linalg.norm(np.maximum(q, 0)) + min(q.max(), 0)
    return np.inf


def accessible(m, d, P, body, r, exclude_bodies=(), tol=1e-4):
    """flag per patch at the CURRENT pose in d: the slot sphere centred at the inflated patch centre clears the floor and
    every collision geom of other bodies except exclude_bodies (the robot) and the object itself."""
    import mujoco
    b = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, body)
    Rb = np.array(d.xmat[b]).reshape(3, 3); pb = np.array(d.xpos[b])
    ex = {mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, n) if isinstance(n, str) else n for n in exclude_bodies}
    env = [g for g in range(m.ngeom) if m.geom_bodyid[g] != b and m.geom_bodyid[g] not in ex and (m.geom_contype[g] or m.geom_conaffinity[g])]
    out = []
    for q in P:
        p = Rb @ q['c'] + pb
        out.append(all(sdf_geom(m, d, g, p) >= r - tol for g in env))
    return np.array(out)


def adjacency_dists(P, obj_sdf, k=8):
    """shortest distance between inflated patch centres on the k-NN graph whose straight segments clear the object
    (obj_sdf(p) > 0 outside). Returns (np, np) with inf for disconnected pairs."""
    import heapq
    C = np.array([q['c'] for q in P]); n = len(C); D0 = np.linalg.norm(C[:, None] - C[None], axis=-1)
    nb = [[] for _ in range(n)]
    for i in range(n):
        for j in np.argsort(D0[i])[1:k + 1]:
            ok = all(obj_sdf(C[i] + s * (C[j] - C[i])) > -1e-9 for s in np.linspace(0, 1, 12))
            if ok: nb[i].append((j, D0[i, j])); nb[j].append((i, D0[i, j]))
    D = np.full((n, n), np.inf)
    for s in range(n):
        D[s, s] = 0; h = [(0., s)]
        while h:
            dd, v = heapq.heappop(h)
            if dd > D[s, v]: continue
            for w, l in nb[v]:
                if dd + l < D[s, w]: D[s, w] = dd + l; heapq.heappush(h, (dd + l, w))
    return D


def planar(P, axes=(1, 2), tol=1e-9):
    """patches whose normal lies in the plane spanned by body axes `axes` (pinch plane y-z), as 2D patches with the
    in-plane tangent (the out-of-plane tangent is dropped); for pop_gen / wrench_lp's planar models."""
    out = []
    for q in P:
        n3 = q['n']
        if abs(np.linalg.norm(n3[list(axes)]) - 1) > 1e-6: continue
        if abs(q['c'][[i for i in range(3) if i not in axes][0]]) > tol and False: continue
        for t in (1, 2):
            tv = q[f't{t}']
            if abs(np.linalg.norm(tv[list(axes)]) - 1) < 1e-6:
                n2 = n3[list(axes)]; t2 = tv[list(axes)]
                if n2[0] * t2[1] - n2[1] * t2[0] < 0: t2 = -t2; lo, hi = -q[f'hi{t}'], -q[f'lo{t}']
                else: lo, hi = q[f'lo{t}'], q[f'hi{t}']
                c_t = float(np.dot(q['c'][list(axes)], t2))
                out.append(dict(name=q['name'], n=n2, t=t2, off=float(np.dot(q['c'][list(axes)], n2)), lo=lo + c_t, hi=hi + c_t,
                                parent=q.get('parent', len(out)), face=q.get('face')))
                break
    return out


def section2d(m, g, r=0.006, e=(0.0, 0.02), chord=1e-3, axis=0):
    """planar patches of the cross-section of geom g by the body plane x_axis = 0 (pinch plane y-z), inflated by r,
    with the slot extent e = (along t for side contacts: the upper pad sphere) handled as in body_patches. Box ->
    rectangle edges; capsule (axis z) -> stadium: two straight sides + arcs of the caps sampled at the chord bound
    (half-width w = sqrt(2 R chord)); cylinder -> rectangle; sphere -> circle arcs. The bottom (n_z < -0.5) is kept and
    flagged by its normal (accessibility drops it at rest)."""
    import mujoco
    t = int(m.geom_type[g]); sz = m.geom_size[g]; out = []
    def seg(n, c, half, name, face):
        n = np.asarray(n, float); n /= np.linalg.norm(n); tv = np.array([-n[1], n[0]])
        if n[1] < -0.5: tv = -tv                          # keep t = +z on both side faces (as M1a)
        if abs(n[1]) < 0.5 and n[0] < 0: tv = -tv
        cc = np.asarray(c, float) + r * n; ct = float(np.dot(cc, tv)); lo, hi = ct - half, ct + half
        if abs(n[0]) > 0.99 and e[1] > 0: hi -= e[1]     # side face: upper pad sphere on the face too
        out.append(dict(name=name, n=n[[0, 1]] if False else np.array([n[0], n[1]]), t=tv, off=float(np.dot(cc, n)), lo=lo, hi=hi,
                        parent=len(out), face=face))
    if t in (mujoco.mjtGeom.mjGEOM_BOX, mujoco.mjtGeom.mjGEOM_CYLINDER):
        hy = sz[1] if t == mujoco.mjtGeom.mjGEOM_BOX else sz[0]; hz = sz[2] if t == mujoco.mjtGeom.mjGEOM_BOX else sz[1]
        seg((1, 0), (hy, 0), hz, '+y', '+y'); seg((-1, 0), (-hy, 0), hz, '-y', '-y'); seg((0, 1), (0, hz), hy, '+z', '+z'); seg((0, -1), (0, -hz), hy, '-z', '-z')
    elif t in (mujoco.mjtGeom.mjGEOM_CAPSULE, mujoco.mjtGeom.mjGEOM_SPHERE):
        R = sz[0]; HL = sz[1] if t == mujoco.mjtGeom.mjGEOM_CAPSULE else 0.0
        if HL > 0: seg((1, 0), (R, 0), HL, '+y', '+y'); seg((-1, 0), (-R, 0), HL, '-y', '-y')
        w = np.sqrt(2 * R * chord); n_a = max(2, int(np.ceil(0.5 * np.pi * R / (2 * w))) * 2)   # arcs per half circle, even
        for sg in (1, -1):
            for i in range(n_a):
                ph = np.pi * (i + 0.5) / n_a          # from +y (0) over the pole to -y (pi)
                n = np.array([np.cos(ph), sg * np.sin(ph)]); half = R * np.sin(0.5 * np.pi / n_a)
                seg(n, np.array([0, sg * HL]) + R * n * np.cos(0.5 * np.pi / n_a), half, f"{'top' if sg > 0 else 'bot'}{i}",
                    '+z' if sg > 0 else '-z')
    else: raise ValueError('section2d: unsupported geom type')
    R3 = quat_mat(m.geom_quat[g])
    if not np.allclose(R3, np.eye(3)) or np.abs(m.geom_pos[g][1:]).max() > 1e-12: raise ValueError('section2d: geom must be body-aligned')
    return out


def save(P, path, planar_=False):
    if planar_:
        np.savez(path, name=np.array([q['name'] for q in P]), n=np.array([q['n'] for q in P]), t=np.array([q['t'] for q in P]),
                 off=np.array([q['off'] for q in P]), lo=np.array([q['lo'] for q in P]), hi=np.array([q['hi'] for q in P]),
                 parent=np.array([q['parent'] for q in P]))
    else:
        keys = ['c', 'n', 't1', 't2', 'lo1', 'hi1', 'lo2', 'hi2', 'off', 'parent', 'geom']
        np.savez(path, name=np.array([q['name'] for q in P]), face=np.array([q.get('face', '') for q in P]),
                 **{k: np.array([q[k] for q in P]) for k in keys})


def check_m1a(P2, pad_dz=0.02):
    """section 2.2 check: the planar (y-z) patch list of the cube minus the bottom face = M1a's faces and knot sets."""
    sys.path.insert(0, '/storage/ice1/5/3/gchou3/tap_sos_jax_paper')
    H = 0.025; Hc = H + 0.006
    ref = {'+y': (np.array([1., 0]), np.array([0., 1]), Hc, -H, H - pad_dz), '-y': (np.array([-1., 0]), np.array([0., 1]), Hc, -H, H - pad_dz),
           '+z': (np.array([0., 1]), np.array([1., 0]), Hc, -H, H)}
    err = 0.0; seen = set()
    for q in P2:
        f = q['face'] if q.get('face') else q['name']
        if f not in ref: continue
        n, t, off, lo, hi = ref[f]; tt = q['t'] if np.dot(q['t'], t) > 0 else -q['t']
        lo2, hi2 = (q['lo'], q['hi']) if np.dot(q['t'], t) > 0 else (-q['hi'], -q['lo'])
        err = max(err, np.abs(q['n'] - n).max(), np.abs(tt - t).max(), abs(q['off'] - off), abs(lo2 - lo), abs(hi2 - hi)); seen.add(f)
    return dict(ok=err < 1e-12 and seen == set(ref), err=float(err), faces=sorted(seen))


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--task', default='GripperCubeLiftAligned'); ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--body', default='cubeA'); ap.add_argument('--r', type=float, default=0.006); ap.add_argument('--e', default='0,0,0')
    ap.add_argument('--grid', type=int, default=1); ap.add_argument('--chord', type=float, default=1e-3); ap.add_argument('--cap', type=int, default=48)
    ap.add_argument('--out', default=''); ap.add_argument('--planar-out', default=''); ap.add_argument('--section', action='store_true'); ap.add_argument('--check-m1a', action='store_true')
    a = ap.parse_args()
    H = 'mujodico/docs'
    for dd in ('handoff_2026-11-23_bench/scripts', 'handoff_2026-11-24_pace/scripts', 'handoff_2026-11-22/scripts'):
        sys.path.insert(0, os.path.join(H, dd))
    import mujoco, bench_tasks as T
    task = T.TASKS[a.task](a.seed); m = task.model; d = mujoco.MjData(m)
    d.qpos[:] = np.asarray(task.x_0)[:m.nq]; mujoco.mj_forward(m, d)
    e = np.array([float(v) for v in a.e.split(',')])
    P = body_patches(m, a.body, a.r, e, a.grid, a.chord, a.cap)
    robot = [m.body(i).name for i in range(m.nbody) if m.body(i).name not in (a.body, 'world') and not m.body(i).name.startswith('cube')]
    acc = accessible(m, d, P, a.body, a.r, exclude_bodies=robot)
    for q, f in zip(P, acc): q['acc0'] = bool(f)
    print(json.dumps(dict(task=a.task, body=a.body, n=len(P), accessible=int(acc.sum()), names=[q['name'] for q in P][:12],
                          inaccessible=[q['name'] for q, f in zip(P, acc) if not f][:12])))
    if a.out: save(P, a.out)
    if a.section:   # planar section of the largest collision geom; drop downward-facing patches (support side)
        import mujoco as _mj
        b = _mj.mj_name2id(m, _mj.mjtObj.mjOBJ_BODY, a.body)
        g = max((g for g in range(m.ngeom) if m.geom_bodyid[g] == b and (m.geom_contype[g] or m.geom_conaffinity[g])), key=lambda g: max(m.geom_size[g]))
        P2 = [q for q in section2d(m, g, a.r, (0.0, e[2]), a.chord) if q['n'][1] > -0.5]
        for j, q in enumerate(P2): q['parent'] = j
        print('section', [(q['name'], np.round(q['n'], 3).tolist(), round(q['off'], 4), round(q['lo'], 4), round(q['hi'], 4)) for q in P2])
    else:
        P2 = planar([q for q, f in zip(P, acc) if f])
    if a.planar_out: save(P2, a.planar_out, planar_=True)
    if a.check_m1a: print('M1a check', check_m1a(P2, pad_dz=-e[2] if e[2] < 0 else e[2]))


if __name__ == '__main__': main()
