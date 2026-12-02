"""Plan A generator (HANDOFF_geometry_scaling.md 2.3): planar pinch POP generated from a patch list.

A1  rows are generated per patch (contact = on the patch plane at both knots, inside its extents, stick, force in its
    cone; free cell j = in the half-space of patch j at both knots, as M1a).
A2  free='merged': one free mode per slot (force zero, position unconstrained) instead of one free cell per patch.
    The prior of a merged relaxation is mapped back to the cell model by merged_to_cells().
Patches come from patches.py (or pinch_face_patches() = M1a's three faces). Rows follow pop_models.pinch_lift line by
line, so with M1a's faces and free='cells' the generated model is M1a (checked by check_equal()).

Registration: importing this module adds 'gen_pinch' to pop_models.MODELS, so pop_round.py / pop_mroot.py can use it
through mroot_geo.py / round_geo.py (which import this module first).
  model kwargs: patches=<npz path or 'm1a'>, free='cells'|'merged', subdiv=<int> (split each patch into n along t)
"""
import os, sys
HERE = os.path.dirname(os.path.abspath(__file__)); PARENT = os.path.dirname(HERE)
for p in (PARENT, HERE):
    if p not in sys.path: sys.path.insert(0, p)
import numpy as np
import pop_models as PM
from pop_models import StromOCP, H_CUBE, R_PAD, PAD_D, STROKE, ZW_MIN, MU_PAD, MU_TABLE, MASS, G, _sq


def pinch_face_patches(pad_dz=0.0, h=H_CUBE, Hc=H_CUBE + R_PAD):
    """M1a's faces as patches in the pad-point frame (cube-relative (y, z), inflated by the pad radius)."""
    out = []
    for j, (n, t) in enumerate([((1., 0.), (0., 1.)), ((-1., 0.), (0., 1.)), ((0., 1.), (1., 0.))]):
        hi = h - (pad_dz if j < 2 else 0.0)
        out.append(dict(name=['+y', '-y', 'top'][j], n=np.array(n), t=np.array(t), off=Hc, lo=-h, hi=hi, parent=j))
    return out


def subdivide(patches, n):
    """split every patch into n equal pieces along its tangent (E3 detail sweep); 'parent' keeps the coarse index."""
    if n <= 1: return patches
    out = []
    for p in patches:
        e = np.linspace(p['lo'], p['hi'], n + 1)
        for q in range(n): out.append(dict(p, name=f"{p['name']}.{q}", lo=float(e[q]), hi=float(e[q + 1])))
    return out


def load_patches(spec, pad_dz=0.0, subdiv=1):
    if spec in (None, 'm1a'): P = pinch_face_patches(pad_dz)
    else:
        z = np.load(spec, allow_pickle=True)
        P = [dict(name=str(z['name'][j]), n=z['n'][j], t=z['t'][j], off=float(z['off'][j]), lo=float(z['lo'][j]), hi=float(z['hi'][j]),
                  parent=int(z['parent'][j]) if 'parent' in z.files else j) for j in range(len(z['n']))]
    return subdivide(P, subdiv)


def gen_pinch(N=15, cy0=0.0, wy0=-0.08, lift=0.08, margin=0.3, dmax=0.05, fmax=4.0, T=2.5, kap=0.0, implied=True,
              name='gen_pinch', pad_dz=0.0, patches='m1a', free='cells', subdiv=1, h_rest=None):
    h = H_CUBE if h_rest is None else float(h_rest); mu = MU_PAD / (1 + margin); mg = MASS * G
    zg = h + lift; wq = 50.0 / N
    faces = load_patches(patches, pad_dz, subdiv); P = len(faces)
    # free modes: one cell per DISTINCT half-space (subdivided patches share their parent's plane) or one merged mode
    if free == 'cells' and patches not in (None, 'm1a') and len(faces) > 3:
        # sector cells for curved sections: cell j = exterior Voronoi region of patch j = its half-space cut by the bisector
        # lines shared with the neighbouring patches (by normal angle), widened by SECT_OV. Neighbouring cells overlap only
        # near their common corner, so the sampler's adjacency respects travel distance around the object.
        ov = 0.005; order = sorted(range(len(faces)), key=lambda j: (np.degrees(np.arctan2(faces[j]['n'][1], faces[j]['n'][0])) + 90.0) % 360.0)   # cut at the open bottom
        cells = []
        for q, j in enumerate(order):
            f = faces[j]; sides = []
            for nb, end in ((order[q - 1] if q > 0 else None, 'lo'), (order[q + 1] if q + 1 < len(order) else None, 'hi')):
                if nb is None: continue
                g = faces[nb]; bis = f['n'] + g['n']; bis = bis / np.linalg.norm(bis)
                pt = np.linalg.solve(np.array([f['n'], g['n']]), [f['off'], g['off']])   # shared polygon vertex
                w = f['n'] - np.dot(f['n'], bis) * bis; w = w / np.linalg.norm(w)
                sides.append((w, float(np.dot(w, pt)) - ov))        # w . r >= w . pt - ov
            cells.append(dict(f, name=f['name'], sides=sides))
    elif free == 'cells':
        cells = []; seen = set()
        for f in faces:
            key = (tuple(np.round(f['n'], 9)), round(f['off'], 9))
            if key not in seen: seen.add(key); cells.append(f)
    else: cells = []
    M = P + (len(cells) if free == 'cells' else 1)
    Hc = faces[0]['off']
    nx, nu = 5, 4 + 2 * M

    def pad_rows(i, x, u, xn):
        cy, cz, yL, yR, zw = x; Cy, Cz, YL, YR, ZW = xn
        py, Py = (yL, YL) if i == 0 else (yR, YR)
        r0 = (py - cy, zw - PAD_D - cz); r1 = (Py - Cy, ZW - PAD_D - Cz)
        fy, fz = u[2 * i], u[2 * i + 1]
        lam = u[4 + M * i: 4 + M * (i + 1)]
        eq, ine = [], []
        for j, f in enumerate(faces):
            n, t, off = f['n'], f['t'], f['off']
            g0 = n[0] * r0[0] + n[1] * r0[1] - off; g1 = n[0] * r1[0] + n[1] * r1[1] - off
            t0 = t[0] * r0[0] + t[1] * r0[1]; t1 = t[0] * r1[0] + t[1] * r1[1]
            fn = -(n[0] * fy + n[1] * fz); ft = t[0] * fy + t[1] * fz
            L = lam[j]
            eq += [L * g0 - kap, L * g1 - kap, L * (t1 - t0)]
            ine += [L * (f['hi'] - t0), L * (t0 - f['lo']), L * (f['hi'] - t1), L * (t1 - f['lo']),
                    L * (mu * fn - ft), L * (mu * fn + ft)]
            if free == 'cells' and P == len(cells):          # M1a row order: the cell rows follow each face
                Lf = lam[P + j]; ine += [Lf * g0, Lf * g1]
        if free == 'cells' and P != len(cells):
            for c_, f in enumerate(cells):
                n, off = f['n'], f['off']; Lf = lam[P + c_]
                ine += [Lf * (n[0] * r0[0] + n[1] * r0[1] - off), Lf * (n[0] * r1[0] + n[1] * r1[1] - off)]
                for w, b in f.get('sides', ()):
                    ine += [Lf * (w[0] * r0[0] + w[1] * r0[1] - b), Lf * (w[0] * r1[0] + w[1] * r1[1] - b)]
        sf = sum(lam[P + 1:], lam[P])
        eq += [sf * fy, sf * fz]
        eq += [l * (1 - l) for l in lam] + [sum((l * l for l in lam[1:]), lam[0] * lam[0]) - 1]
        if implied: eq += [lam[a] * lam[b] for a in range(M) for b in range(a + 1, M)]
        return eq, ine

    def dyn(x, u, xn):
        cy, cz = x[0], x[1]; Cy, Cz = xn[0], xn[1]
        Nn = mg - u[1] - u[3]
        return [Nn * (Cz - h) - kap, Nn * (Cy - cy)]

    def seq(xn): return []

    def sin_(xn):
        cy, cz, yL, yR, zw = xn
        q2 = yL - yR - 2 * R_PAD
        return [cz - h, 0.3 - cz, 1 - _sq(cy * (1 / 0.3)), 1 - _sq(yL * (1 / 0.35)), 1 - _sq(yR * (1 / 0.35)),
                zw - ZW_MIN, 0.35 - zw, q2, 2 * STROKE - q2]

    def uin(u): return [1 - _sq(u[i] * (1 / fmax)) for i in range(4)]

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

    knots = []
    # workspace floor of the pad point relative to the object at rest (wrist floor ZW_MIN): without it, half-space free
    # cells of curved patches intersect UNDER the object and the sampler's adjacency lets pads pass beneath it.
    # Added only for patch lists from files (M1a's own knot sets stay identical for the HA1 check).
    zf = ZW_MIN - PAD_D - h; flo = ([[0.0, -1.0]], [-zf]) if patches not in (None, 'm1a') else ([], [])
    for f in faces: knots.append(([list(f['n'])], [f['off']], [list(f['t']), list(-f['t'])] + flo[0], [f['hi'], -f['lo']] + flo[1]))
    if free == 'cells':
        for f in cells:
            sa = [list(-np.asarray(w)) for w, b in f.get('sides', ())]; sb = [-b for w, b in f.get('sides', ())]
            knots.append(([], [], [list(-f['n'])] + sa + flo[0], [-f['off']] + sb + flo[1]))
    else:
        knots.append(([], [], [[0.0, 0.0]], [1.0]))          # unconstrained (dummy row keeps pop_round's dim lookup)
    modes = [f"c{f['name']}" for f in faces] + ([f"f{f['name']}" for f in cells] if free == 'cells' else ['free'])
    x0 = np.array([cy0, h, wy0 + 0.04 + R_PAD, wy0 - 0.04 - R_PAD, 0.15])
    xscale = np.array([0.3, 0.3, 0.35, 0.35, 0.35]); uscale = np.r_[[fmax] * 4, [1.] * (2 * M)]
    o = StromOCP(name, nx, nu, N, xscale, uscale, dyn, seq, sin_, uin, x0, np.zeros(nx), 1.,
                 dict(dt=T / N, cy0=cy0, wy0=wy0, zg=zg, mu=mu, mg=mg, Hc=Hc, kap=kap, margin=margin, dmax=dmax,
                      groups=[('L', list(range(4, 4 + M))), ('R', list(range(4 + M, 4 + 2 * M)))], modes=modes,
                      x_names=['cy', 'cz', 'yL', 'yR', 'zw'], knot_sets=knots, n_contact=P, free=free,
                      parents=[f['parent'] for f in faces], h_rest=h,
                      patch_n=[list(map(float, f['n'])) for f in faces], patch_t=[list(map(float, f['t'])) for f in faces],
                      patch_off=[float(f['off']) for f in faces], patch_lo=[float(f['lo']) for f in faces], patch_hi=[float(f['hi']) for f in faces],
                      pad_points=lambda x: [(x[2] - x[0], x[4] - PAD_D - x[1]), (x[3] - x[0], x[4] - PAD_D - x[1])],
                      u_names=['fLy', 'fLz', 'fRy', 'fRz'] + [f'lL{j}' for j in range(M)] + [f'lR{j}' for j in range(M)]),
                 stage_eq=stage_eq, stage_ineq=stage_ineq, cost=cost)
    return o


def merged_to_cells(o_m, o_c, X, U):
    """A2: map a merged-free prior (o_m) to a cell model (o_c) with the same contact patches. Contact columns copy over;
    the free mass of each slot is split evenly over the cells that contain the relaxation's mean pad point at knots k
    and k+1 (all cells if none does)."""
    N = o_m.N; P = o_m.meta['n_contact']; Mc = len(o_c.meta['groups'][0][1]); Kc = o_c.meta['knot_sets']
    Uc = np.zeros((N, o_c.nu)); Uc[:, :4] = U[:, :4]
    for g, ((_, ixm), (_, ixc)) in enumerate(zip(o_m.meta['groups'], o_c.meta['groups'])):
        for k in range(N):
            col = np.clip(U[k, ixm], 0, None); col = col / max(col.sum(), 1e-12)
            Uc[k, ixc[:P]] = col[:P]
            pts = [np.asarray(o_c.meta['pad_points'](X[kk])[g], float) for kk in (k, k + 1)]
            adm = [c for c in range(P, Mc) if all(np.dot(Kc[c][2][0], r) <= Kc[c][3][0] + 1e-9 for r in pts)]
            adm = adm or list(range(P, Mc))
            for c in adm: Uc[k, ixc[c]] = col[P] / len(adm)
    return Uc


def check_equal(N=15, seed=3, kw=None, trials=50):
    """HA1 part 1: the generated model (M1a faces, free cells) equals pinch_lift row by row on random points."""
    kw = dict(kw or {})
    o1 = PM.make('pinch_lift', N, seed, **dict(kw)); o2 = PM.make('gen_pinch', N, seed, **dict(kw))
    rng = np.random.default_rng(0); err = 0.0
    for _ in range(trials):
        x = rng.normal(size=5) * 0.05; xn = rng.normal(size=5) * 0.05; u = rng.normal(size=16)
        for f in ('stage_eq', 'stage_ineq'):
            a = np.array(getattr(o1, f)(list(x), list(u), list(xn)), float); b = np.array(getattr(o2, f)(list(x), list(u), list(xn)), float)
            if a.shape != b.shape: return dict(ok=False, why=f'{f} shape {a.shape} vs {b.shape}')
            err = max(err, float(np.abs(a - b).max()))
        for k in (0, N - 1):
            err = max(err, abs(o1.cost(list(x), list(u), list(xn), k) - o2.cost(list(x), list(u), list(xn), k)))
    kn = max(abs(np.asarray(a_, float) - np.asarray(b_, float)).max() if len(a_) else 0.0
             for A, B in zip(o1.meta['knot_sets'], o2.meta['knot_sets']) for a_, b_ in zip(A, B))
    return dict(ok=err < 1e-12 and kn < 1e-12, max_row_err=err, knot_err=float(kn), x0_err=float(np.abs(o1.x0 - o2.x0).max()))


def register():
    PM.MODELS['gen_pinch'] = gen_pinch
    if not getattr(PM, '_geo_wrapped', False):
        orig = PM.make
        def make(name, N=15, seed=-1, **kw):
            if name.startswith('gen_pinch'):      # same seed map as the pinch models (wrist start relative to the cube)
                kw2 = dict(kw); yawtask = kw2.pop('yaw', False); smap = kw2.pop('seedmap', None)
                if smap and seed >= 0:          # per-seed kwargs read from the MuJoCo task (task_kw.py)
                    import json as _j
                    e = _j.load(open(smap))[str(seed)]; kw2.setdefault('wy0', e['wy0']); kw2.setdefault('h_rest', e['h_rest'])
                    kw2.setdefault('lift', e['lift'])
                    return gen_pinch(N=N, **kw2)
                rng = np.random.default_rng(5000 + seed) if seed >= 0 else None
                if rng is not None:
                    ax = 0.10 + rng.uniform(-0.03, 0.03); ay = 0.08 + rng.uniform(-0.03, 0.03)
                    if not yawtask: kw2.setdefault('wy0', -ay)
                    else:
                        rng.uniform(-0.03, 0.03); rng.uniform(-0.03, 0.03); ya = rng.uniform(-0.5, 0.5, 2)[0]
                        kw2.setdefault('wy0', ax * np.sin(ya) - ay * np.cos(ya))
                return gen_pinch(N=N, **kw2)
            if name == 'grip3d_nw':                # grip3d without the jaw-opening preference (it rewards diagonal edge pinches)
                from dataclasses import replace
                o = orig('grip3d', N, seed, **kw); zg = o.meta['zg']; Nn = o.N; wq = 50.0 / Nn
                def cost(x, u, xn, k):
                    w = wq * (1 + (40. if k == Nn - 1 else 0.))
                    return w * 100 * (_sq(xn[0]) + _sq(xn[1]) + _sq(xn[2] - zg)) + wq * 1e-2 * _sq(xn[7] - 0.15)
                o2 = replace(o, cost=cost); o2.meta['witness'] = o.meta.get('witness'); return o2
            if name == 'grip3d_stack':             # cube stack: goal = B's top (A frame), B as a quadratic dome obstacle, no opening term
                from dataclasses import replace
                import json as _j
                kw2 = dict(kw); smap = kw2.pop('seedmap'); e = _j.load(open(smap))[str(seed)]
                h = H_CUBE; o = orig('grip3d', N, seed, lift=2 * h, **kw2); gx, gy = e['gx'], e['gy']; zg = o.meta['zg']; Nn = o.N; wq = 50.0 / Nn
                R2 = (2 * h * 2 ** 0.5 + 0.005) ** 2; kap = 2 * h / R2
                def cost(x, u, xn, k):
                    w = wq * (1 + (40. if k == Nn - 1 else 0.))
                    return w * 100 * (_sq(xn[0] - gx) + _sq(xn[1] - gy) + _sq(xn[2] - zg)) + wq * 1e-2 * _sq(xn[7] - 0.15)
                sin0 = o.state_ineq
                def sin_(xn):   # A's centre above a dome over B: cz >= h + kap (R^2 - d^2) (= 3h at d = 0, = h at d = R)
                    return list(sin0(xn)) + [xn[2] - h - kap * (R2 - _sq(xn[0] - gx) - _sq(xn[1] - gy))]
                o2 = replace(o, cost=cost, state_ineq=sin_); o2.meta.update(gx=gx, gy=gy, dyaw=e['dyaw'], witness=None); return o2
            if name == 'pinch_allegro_tool':       # Allegro planar pinch of a tool handle (per-seed settings from tool_kw.py)
                import json as _j
                kw2 = dict(kw); e = _j.load(open(kw2.pop('seedmap')))[str(seed)]; ob = 'tool_' + e['obj']
                PM.ALG_OBJ[ob] = dict(r_bar=e['r_bar'], bar_z=e['bar_z'], mass=e['mass'], support=e['support'])
                o = orig('pinch_allegro', N, -1, obj=ob, wy0=e['wy0'], wz0=e['wz0'], **kw2); o.meta['obj'] = ob; return o
            return orig(name, N, seed, **kw)
        PM.make = make; PM._geo_wrapped = True


register()

if __name__ == '__main__':
    import json
    for kw in ({}, {'dmax': 0.03, 'pad_dz': 0.02}, {'dmax': 0.03, 'pad_dz': 0.02, 'yaw': True}):
        print('HA1 rows', kw, check_equal(kw=kw))
    o = PM.make('gen_pinch', 15, 3, dmax=0.03, pad_dz=0.02)
    o1 = PM.make('pinch_lift', 15, 3, dmax=0.03, pad_dz=0.02)
    X, U = PM.pinch_lift_witness(o1)
    print('witness on generated', PM.check_model(o, X, U))
    om = PM.make('gen_pinch', 15, 3, dmax=0.03, pad_dz=0.02, free='merged')
    print('merged nu', om.nu, 'modes', om.meta['modes'])
    for n in (1, 2, 4, 8):
        o = PM.make('gen_pinch', 15, 3, dmax=0.03, pad_dz=0.02, subdiv=n)
        print('subdiv', n, 'nu', o.nu, 'modes/pad', len(o.meta['modes']))
