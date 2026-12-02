"""Plan B in 3D (E8.1): SA-1 wrench LP prior for the 3D gripper model grip3d (pop_models.grip3d), written in the
pop_mroot format so pop_round.py (grip3d classifier, Markov sampler) and kseed.py (3D plans) run unchanged.

Geometry from the model only: contact patches = grip3d's side-face knot sets (cube frame, inflated by the pad radius,
z range shrunk by pad_dz); force AND torque balance about the cube centre (grip3d has torque rows); reach times from the
L-inf shortest clear path (per-coordinate speed bound dmax) around the inflated cube, above the pad floor; parallel-jaw
kinematics as pairwise exclusions (the two pads face each other: only opposite-normal patch pairs are compatible).
Prior: contact = LP activity; free mass split over the free cells containing the guessed pad point; 20% mix with the
reach-admissible uniform distribution (sa1m, the E1 winner).

  python wrench_lp3d.py --seeds 40-79 --out results/geo/g3lp_Y [--mix 0.2]
"""
import os, sys, json, time, argparse
HERE = os.path.dirname(os.path.abspath(__file__)); PARENT = os.path.dirname(HERE)
for p in (PARENT, HERE): sys.path.insert(0, p)
import numpy as np
from wrench_lp import wrench_lp_sa1, shortest_dists, seeds_of


def g3_patches(o):
    K = o.meta['knot_sets']; out = []
    for j in range(4):
        Ae, be, Au, bu = K[j]; n = np.asarray(Ae[0], float); off = float(be[0])
        t = np.asarray(Au[0], float); hz_hi, hz_lo = float(bu[2]), -float(bu[3]); ht = float(bu[0])
        c = n * off + np.array([0, 0, 0.5 * (hz_hi + hz_lo)])
        out.append(dict(c=c, n=n, T=np.stack([t, [0, 0, 1.]], 1), half=(ht, 0.5 * (hz_hi - hz_lo)), t=t))
    return out


def g3_oracle(o, gamma=0.1, mix=0.2, f_ref=None, rho_e=100.):
    from pop_models import ZW_MIN, PAD_D, H_CUBE, MU_TABLE
    N = o.N; m = o.meta; dmax = 0.03; h = H_CUBE; Hc = m['Hc']
    pts = [np.asarray(p, float) for p in m['pad_points'](np.asarray(o.x0, float))]
    P_ = g3_patches(o); P = len(P_); S = 2
    zf = ZW_MIN - PAD_D - h
    def sdf(p):
        p = np.asarray(p); q = np.abs(p[:2]) - Hc; d_obj = max(q.max(), p[2] - Hc)   # inflated box, open downward
        return min(d_obj, p[2] - zf)
    ws = [np.array([sx * Hc, sy * Hc, Hc]) * 1.0001 for sx in (-1, 1) for sy in (-1, 1)]      # top corners
    ws += [np.array([sx * Hc, 0, Hc]) * 1.0001 for sx in (-1, 1)] + [np.array([0, sy * Hc, Hc]) * 1.0001 for sy in (-1, 1)]
    reach = np.zeros((S, P), int); paths = {}
    for i, p in enumerate(pts):
        tg = []
        for pj in P_:
            ht, hz = pj['half']
            tg += [pj['c'] + pj['t'] * a + np.array([0, 0, b]) for a in (-ht, 0, ht) for b in (-hz, 0, hz)]
        D, PTH = shortest_dists(p, tg, ws, sdf, ord=np.inf)
        for j in range(P):
            jj = int(np.argmin(D[9 * j:9 * j + 9])); d = D[9 * j + jj]
            paths[(i, j)] = list(PTH[9 * j + jj]) + [P_[j]['c'] * 1.0]     # guess ends at the patch centre (the LP's force point)
            reach[i, j] = int(np.ceil(d / dmax - 1e-9)) if np.isfinite(d) else N + 1
    excl = [((0, a), (1, b)) for a in range(P) for b in range(P) if np.dot(P_[a]['n'], P_[b]['n']) > -0.5]
    rest = [k == 0 for k in range(N)] if False else [False] * N         # nominal path: straight lift over all N steps
    grav = np.array([0., 0., -m['mg']])
    sup = dict(n=np.array([0, 0, 1.]), T=np.array([[1., 0], [0, 1.], [0, 0]]), mu=MU_TABLE, points=[np.array([0, 0, -h])])
    patches = [dict(c=q['c'], n=q['n'], T=q['T']) for q in P_]
    r = wrench_lp_sa1(patches, [dict(start=p) for p in pts], rest, grav, m['mu'], N, f_ref=f_ref, gamma=gamma, rho_e=rho_e,
                      exclusions=excl, support=sup, torque=True, reach=reach, fmax=4.0)
    info = dict(status=r['status'], lp_s=r.get('s'), reach=reach.tolist(), n_excl=len(excl))
    if r['status'] != 'ok': return None, None, info
    info.update(slack=float(np.sum(r['slack'])), nvar=r['nvar'])
    a = r['a']
    # guessed pad paths (cube frame): travel the shortest clear path to the first active patch, then stay on it
    rel = np.zeros((N + 1, S, 3))
    for i in range(S):
        act = a[:, i, :].sum(1) > 1e-6
        if not act.any(): rel[:, i] = pts[i]; continue
        k1 = int(np.argmax(act)); j = int(a[k1, i].argmax()); pth = paths[(i, j)]
        seg = np.r_[0, np.cumsum([np.linalg.norm(pth[q + 1] - pth[q]) for q in range(len(pth) - 1)])]; L = seg[-1]
        for k in range(N + 1):
            s_ = L if k >= k1 else L * k / max(k1, 1)
            q = min(np.searchsorted(seg, s_, side='right') - 1, len(pth) - 2)
            w = 0 if seg[q + 1] - seg[q] < 1e-12 else (s_ - seg[q]) / (seg[q + 1] - seg[q])
            rel[k, i] = pth[q] + w * (pth[q + 1] - pth[q])
    sN = np.arange(N + 1) / N; path_z = h + (m['zg'] - h) * sN
    X = np.zeros((N + 1, 8)); X[:, 2] = path_z; X[:, 0] = m.get('gx', 0.0) * sN; X[:, 1] = m.get('gy', 0.0) * sN
    X[:, 3] = X[:, 0] + rel[:, 0, 0]; X[:, 4] = X[:, 1] + rel[:, 0, 1]; X[:, 5] = X[:, 0] + rel[:, 1, 0]; X[:, 6] = X[:, 1] + rel[:, 1, 1]
    X[:, 7] = np.maximum(0.5 * (rel[:, 0, 2] + rel[:, 1, 2]) + path_z + PAD_D, ZW_MIN); X[0] = o.x0
    U = np.zeros((N, o.nu)); K = m['knot_sets']; groups = [ix for _, ix in m['groups']]; M = len(groups[0])
    for k in range(N):
        for i in range(S):
            f = sum(-r['fn'][k, i, j] * P_[j]['n'] + P_[j]['T'] @ r['ft'][k, i, j] for j in range(P))
            U[k, 3 * i:3 * i + 3] = f
            act = np.clip(a[k, i], 0, 1); col = np.zeros(M); col[:P] = act; free = max(0.0, 1 - act.sum())
            adm = [c for c in range(P, M) if all(np.dot(row, rel[kk, i]) <= b + 1e-9 for kk in (k, k + 1) for row, b in zip(K[c][2], K[c][3]))]
            adm = adm or list(range(P, M))
            for c in adm: col[c] = free / len(adm)
            if mix > 0:
                ad = np.array([1.0 if (j >= P or k >= reach[i, j]) else 0.0 for j in range(M)])
                col = (1 - mix) * col / max(col.sum(), 1e-12) + mix * ad / ad.sum()
            U[k, groups[i]] = col
    return X, U, info


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--seeds', required=True); ap.add_argument('--N', type=int, default=12); ap.add_argument('--mix', type=float, default=0.2)
    ap.add_argument('--gamma', type=float, default=0.1); ap.add_argument('--kw', default='{}'); ap.add_argument('--out', required=True); ap.add_argument('--model', default='grip3d')
    a = ap.parse_args()
    import pop_gen  # noqa: F401  (grip3d_nw / grip3d_stack wrappers)
    import pop_models as PM
    for s in seeds_of(a.seeds):
        t = time.perf_counter(); o = PM.make(a.model, a.N, s, **json.loads(a.kw))
        X, U, info = g3_oracle(o, gamma=a.gamma, mix=a.mix)
        info.update(seed=s, wall=time.perf_counter() - t)
        if X is not None:
            np.savez_compressed(f'{a.out}_s{s}_round.npz', X_round=X, U_round=U)
            import pop_round as PR
            Pm = PR.probs(o, U); info['prior_argmax'] = [' '.join(str(v) for v in Pm[:, g].argmax(1)) for g in range(2)]
        with open(a.out + '.jsonl', 'a') as fh: fh.write(json.dumps(info, default=float) + '\n')
        print('ROW', json.dumps(info, default=float), flush=True)


if __name__ == '__main__': main()
