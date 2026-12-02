"""S9: patch-level wrench LP + deterministic conditional rounding (replaces region sampling in the candidate step).

Why not the SA-1 LP at patch level: lp.wrench_lp_sa1 has S x (P + 1) worlds of S x P conditional copies per stage
(~4 S^2 P^2 variables + world copies of every pair exclusion); at patch level (P ~ 150-600 per object) that is 10^6-10^7
variables per stage, beyond HiGHS and the GPU block IPM (lp_ipm / block_ipm2 exploit the SA-1 world-block structure at
K = 12 regions). Instead the conditioning is done EXPLICITLY: a small unconditional (level-0) LP over every
(slot, surface patch) pair, and each rounding step fixes one assignment and re-solves -> the re-solve IS the LP of that
world (fixed slot on its patch, kinematically incompatible pairs removed), exact rather than relaxed.

Model (everything from Scene + Kin, as lp.build):
  candidates  every surface patch clear of the environment at the start (kin.clear_of_env) that a slot can touch (Scene);
              per (slot i, patch j): earliest arrival knot reach[i, j] (lp.build's rule); pairs with reach > N - 2 dropped
              (as plan.sample_grasps).
  exclusions  slot pair (i, i2) on patches (j, j2): the needed core distance |c_ij - c_i2j2| (c = p + r n) must lie in the
              pair's sampled range [Dmin - eps, Dmax + eps] (kin.Kin) and the cores must not overlap (>= r_i + r_i2);
              eps = 2 mm + sqrt(2) x patch spacing (a patch stands for a cell of the surface).
  held LP     the object held off its support (the sampler's held step = last knot): per pair activity a in [0, 1],
              normal force fn <= f_ref a, friction pyramid (mu / (1 + MARGIN)), sum_j a_ij <= 1 per slot; force + torque
              balance of gravity (object frame at the start orientation, torque about the COM, torque rows / object
              size) with L1 slack (cost RHO); optional disturbance scenarios (ROUND_DIST x mg force / x mg L torque
              along +-axes, each with its own forces, shared activities: a grasp-wrench margin).
              Cost: sum a (1 + TIME_W x reach): fewer contacts, earlier arrival.
Rounding (deterministic): commit the most active unassigned (slot, patch), remove the patches incompatible with it,
re-solve; repeat until the LP balances with zero slack and no unassigned slot carries activity (those slots are free).
Top candidates: the first commitment is branched over the M_FIRST best (slot, patch) pairs of the root LP (activity, then
reduced cost; spatially distinct per slot), each completed greedily; deduplicated (same contact slots, points within DIV);
ranked by (slack > tol, LP cost of the rounding).
Timing: all contact slots close at onset kc = max reach of the committed pairs (clamped to [1, N - 4]), as the sampler;
the LP picks it through the TIME_W cost on reach.
Output per candidate (format of plan.sample_grasps on the patch-level B, see build_patch): c (N, S) patch index from kc
on, Pn = free; pts / nrm (S, 3) body-frame contact point and outward normal (zeros for free slots); onset kc.

  python lp_round.py <Task:seed> [--top 8]     -> candidates + timing
"""
import os, sys, time
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path[:0] = [HERE, os.path.join(os.path.dirname(HERE), 'geo')]
from scene import quat_mat, tangents
from kin import clear_of_env, slot_core
import lp as L

TIME_W = float(os.environ.get('ROUND_TIME_W', '0.05'))    # activity cost per knot of earliest arrival (setting)
DIST = float(os.environ.get('ROUND_DIST', '0.0'))          # disturbance-scenario magnitude (x mg, x mg L) (setting)
M_FIRST = int(os.environ.get('ROUND_FIRST', '24'))         # first-commitment branches (setting)
RHO = 100.0
EDGE_K = float(os.environ.get('ROUND_EDGE_K', '2'))         # edge clearance in patch spacings (0 = off) (setting)
EDGE_DEG = 60.0                                               # normal turn that counts as an edge (deg)
RANK = os.environ.get('ROUND_RANK', 'cost_m')   # 'margin': by grasp wrench margin | 'cost': LP cost | 'cost_m': LP cost among margin >= MARGIN_MIN first
MARGIN_MIN = float(os.environ.get('ROUND_MARGIN_MIN', '0.25'))
DIST_W = float(os.environ.get('ROUND_DIST_W', '10'))        # activity cost per m of slot travel from its start position (setting)
ACT_MIN = 1e-4
SLACK_TOL = 1e-6


def spacing(P):
    from scipy.spatial import cKDTree
    d, _ = cKDTree(P).query(P, 2); return float(np.median(d[:, 1]))


def build_patch(S, K_, N=15, obj=0):
    """lp.build at patch level: one 'region' per surface patch (same dict keys; exclusions as a matrix EX instead of a list)."""
    m = S.m; d = S.d; o = S.objects[obj]; P = o['patches']; slots = o['slots']; Sn = len(slots)
    free = clear_of_env(S, obj); idx = [k for k in np.nonzero(free)[0] if len(P['slots'][k])]
    h = spacing(P['p'])
    if EDGE_K > 0:   # keep contacts away from surface edges: no patch within EDGE_K x spacing whose normal turns by > EDGE_DEG
        from scipy.spatial import cKDTree
        tr = cKDTree(P['p']); cth = np.cos(np.radians(EDGE_DEG))
        far = [k for k in idx if all(P['n'][k] @ P['n'][m_] >= cth for m_ in tr.query_ball_point(P['p'][k], EDGE_K * h))]
        if len(far) >= 4: idx = far
    R = [dict(c=P['p'][k] - o['com'], c_body=P['p'][k].copy(), n=P['n'][k].copy(), T=np.asarray(P['T'][k]).reshape(3, 2), ext=0.0,
              members=np.array([k]), slots=sorted(P['slots'][k])) for k in idx]
    Pn = len(R); T_tot = S.task.horizon * m.opt.timestep; dt_k = T_tot / N
    Rb = quat_mat(o['start'][3:]); pb = o['start'][:3]
    core0 = {g: slot_core(m, d, g)[0].mean(0) for g in slots}; rad = {g: K_.radius[g] for g in slots}
    pp = np.array([r['c_body'] for r in R]); nn = np.array([r['n'] for r in R])
    reach = np.full((Sn, Pn), N + 1, int); dist = np.full((Sn, Pn), np.inf)
    for i, g in enumerate(slots):
        w = pb + (pp + rad[g] * nn) @ Rb.T; dd = np.linalg.norm(w - core0[g], axis=1); t = np.ceil(dd / (L.V * dt_k)).astype(int)
        ok = np.array([g in r['slots'] for r in R]); reach[i, ok] = t[ok]; dist[i, ok] = dd[ok]
    first = np.sort(reach.min(1)); k_lift = int(min(first[1] if len(first) > 1 else first[0], N - 2))
    rest = [k < k_lift for k in range(N)]
    eps = 0.002 + np.sqrt(2) * h; EX = {}
    for i in range(Sn):
        for i2 in range(i + 1, Sn):
            a, b = K_.idx[slots[i]], K_.idx[slots[i2]]; lo = max(K_.Dmin[a, b] - eps, rad[slots[i]] + rad[slots[i2]]); hi = K_.Dmax[a, b] + eps
            Ci = pp + rad[slots[i]] * nn; Cj = pp + rad[slots[i2]] * nn
            D = np.linalg.norm(Ci[:, None] - Cj[None], axis=-1); EX[(i, i2)] = (D < lo) | (D > hi); EX[(i2, i)] = EX[(i, i2)].T
    mg = 9.81 * o['mass']; grav = Rb.T @ np.array([0, 0, -mg])
    mu = float(min(m.geom_friction[g][0] for g in o['geoms'])) / (1 + L.MARGIN)
    sup = None
    if o['supports']:
        ns = -np.mean([s['n_obj'] for s in o['supports']], 0); ns /= np.linalg.norm(ns)
        sup = dict(n=ns, T=tangents(ns), mu=min(s['mu'] for s in o['supports']) / (1 + L.MARGIN), points=[s['p'] - o['com'] for s in o['supports']])
    patches = [dict(c=r['c'], n=r['n'], T=r['T']) for r in R]
    return dict(R=R, slots=slots, patches=patches, reach=reach, dist=dist, rest=rest, k_lift=k_lift, excl=[], EX=EX, grav=grav, mu=mu, support=sup,
                N=N, mg=mg, h=h, eps=eps, size=float(np.linalg.norm(pp - o['com'], axis=1).max()))


class HeldLP:
    """level-0 held-step LP over (slot, patch) pairs; solve(fixed) re-solves with assignments fixed (bounds only)."""
    def __init__(self, B, dist=DIST):
        import scipy.sparse as sp
        Sn, Pn, N = len(B['slots']), len(B['R']), B['N']; self.B = B; self.Sn, self.Pn = Sn, Pn
        self.pairs = [(i, j) for i in range(Sn) for j in range(Pn) if B['reach'][i, j] <= N - 2]
        M = len(self.pairs); self.M = M; self.pid = {p: k for k, p in enumerate(self.pairs)}
        mg = B['mg']; Lc = max(B['size'], 1e-3); mu = B['mu']; mup = mu / np.sqrt(2); fref = 4 * mg / mu
        scen = [np.zeros(6)]
        if dist > 0:
            for q in range(6):
                for sg in (1, -1):
                    w = np.zeros(6); w[q] = sg * dist * mg * (1.0 if q < 3 else Lc); scen.append(w)
        ns = len(scen); self.ns = ns
        # columns: a (M) | per scenario: fn (M), ft1 (M), ft2 (M) | per scenario: ep (6), em (6)
        nv = M + 3 * M * ns + 12 * ns; self.nv = nv
        fo = lambda s: M + 3 * M * s
        so = M + 3 * M * ns
        c = np.zeros(nv); c[:M] = [1.0 + TIME_W * B['reach'][i, j] + DIST_W * B['dist'][i, j] for i, j in self.pairs]; c[so:] = RHO
        rows, cols, vals = [], [], []; r = 0; b_ub = []
        ar = np.arange(M)
        for s in range(ns):
            f0 = fo(s)
            rows += list(r + ar); cols += list(f0 + ar); vals += [1.0] * M; rows += list(r + ar); cols += list(ar); vals += [-fref] * M; r += M; b_ub += [0.0] * M
            for t in (1, 2):
                for sg in (1.0, -1.0):
                    rows += list(r + ar); cols += list(f0 + t * M + ar); vals += [sg] * M; rows += list(r + ar); cols += list(f0 + ar); vals += [-mup] * M; r += M; b_ub += [0.0] * M
        for i in range(Sn):
            ks = [k for k, (i_, _) in enumerate(self.pairs) if i_ == i]; rows += [r] * len(ks); cols += ks; vals += [1.0] * len(ks); r += 1; b_ub.append(1.0)
        self.row_lo = r                                       # per slot: -sum_j a_ij <= -lo_i (lo_i = 1: slot must make contact)
        for i in range(Sn):
            ks = [k for k, (i_, _) in enumerate(self.pairs) if i_ == i]; rows += [r] * len(ks); cols += ks; vals += [-1.0] * len(ks); r += 1; b_ub.append(0.0)
        self.A_ub = sp.csr_matrix((vals, (rows, cols)), shape=(r, nv)); self.b_ub = np.array(b_ub)
        # balance: per scenario 6 rows (force; torque about the COM / Lc)
        cc = np.array([B['R'][j]['c'] for _, j in self.pairs]); nn = np.array([B['R'][j]['n'] for _, j in self.pairs])
        TT = np.array([B['R'][j]['T'] for _, j in self.pairs])
        Wn = np.concatenate([-nn, np.cross(cc, -nn) / Lc], 1); Wt = [np.concatenate([TT[:, :, t], np.cross(cc, TT[:, :, t]) / Lc], 1) for t in range(2)]
        rows, cols, vals = [], [], []; b_eq = []
        for s in range(ns):
            f0 = fo(s)
            for q in range(6):
                rr = 6 * s + q
                for blk, W in ((0, Wn), (1, Wt[0]), (2, Wt[1])):
                    nz = np.nonzero(np.abs(W[:, q]) > 1e-12)[0]; rows += [rr] * len(nz); cols += list(f0 + blk * M + nz); vals += list(W[nz, q])
                rows += [rr, rr]; cols += [so + 12 * s + q, so + 12 * s + 6 + q]; vals += [1.0, -1.0]
                g = (B['grav'][q] if q < 3 else 0.0) + scen[s][q] / (1.0 if q < 3 else Lc)
                b_eq.append(-g)
        self.A_eq = sp.csr_matrix((vals, (rows, cols)), shape=(6 * ns, nv)); self.b_eq = np.array(b_eq); self.c = c
        lb = np.zeros(nv); ub = np.full(nv, np.inf); ub[:M] = 1.0
        for s in range(ns):
            f0 = fo(s); ub[f0:f0 + M] = fref; lb[f0 + M:f0 + 3 * M] = -np.inf
        self.lb0, self.ub0 = lb, ub; self.so = so; self.n_solve = 0; self.t_solve = 0.0
        # per pair: slot-pair exclusion lookups
        self.slot_pairs = {i: np.array([k for k, (i_, _) in enumerate(self.pairs) if i_ == i]) for i in range(Sn)}
        self.patch_of = np.array([j for _, j in self.pairs])

    def bounds(self, fixed):
        lb, ub = self.lb0.copy(), self.ub0.copy(); B = self.B
        for i, j in fixed.items():
            ub[self.slot_pairs[i]] = 0.0
            if j >= 0:
                if (i, j) not in self.pid: return None
                k = self.pid[(i, j)]; lb[k] = ub[k] = 1.0
                for i2 in range(self.Sn):
                    if i2 == i or i2 in fixed: continue
                    ks = self.slot_pairs[i2]
                    if len(ks): ub[ks[B['EX'][(i, i2)][j, self.patch_of[ks]]]] = 0.0
        for i, j in fixed.items():          # two fixed contacts must be compatible
            for i2, j2 in fixed.items():
                if i < i2 and j >= 0 and j2 >= 0 and B['EX'][(i, i2)][j, j2]: return None
        return lb, ub

    def solve(self, fixed, must=()):
        from scipy.optimize import linprog
        bd = self.bounds(fixed)
        if bd is None: return None
        b_ub = self.b_ub.copy()
        for i in must:
            if i not in fixed: b_ub[self.row_lo + i] = -1.0
        t = time.perf_counter()
        r = linprog(self.c, A_ub=self.A_ub, b_ub=b_ub, A_eq=self.A_eq, b_eq=self.b_eq, bounds=np.c_[bd[0], bd[1]], method='highs')
        self.n_solve += 1; self.t_solve += time.perf_counter() - t
        if r.status != 0: return None
        x = r.x; a = x[:self.M]; slack = float(x[self.so:].sum())
        rc = np.asarray(r.lower.marginals)[:self.M] if getattr(r, 'lower', None) is not None else np.zeros(self.M)
        return dict(a=a, slack=slack, obj=float(r.fun), rc=rc, x=x)


def complete(H, fixed, must=()):
    """greedy conditional rounding from a partial assignment (slots in `must` have to make contact). Returns (fixed, lp
    result) or None."""
    fixed = dict(fixed)
    while True:
        r = H.solve(fixed, must)
        if r is None: return None
        un = [i for i in range(H.Sn) if i not in fixed]
        best, bk = 0.0, None
        for i in un:
            ks = H.slot_pairs[i]
            if len(ks):
                k = ks[np.argmax(r['a'][ks])]
                if r['a'][k] > best: best, bk = r['a'][k], k
        if bk is None or best < ACT_MIN:
            for i in un: fixed[i] = -1
            if un: r = H.solve(fixed, must)
            return (fixed, r) if r is not None else None
        i, j = H.pairs[bk]; fixed[i] = int(j)


def margin(B, assign):
    """grasp wrench margin of a rounded grasp (fixed contacts, nothing else): the largest t such that, for each of the 12
    disturbances +-e_q (force t mg along an axis, or torque t mg L about it, L = object size), the contacts alone balance
    gravity plus the disturbance within their friction pyramids and the LP's force bound. One small LP (scenario forces
    independent, t shared). 0 = holds gravity but no margin in some direction; < 0 = cannot hold gravity (t = -1 marker)."""
    from scipy.optimize import linprog
    con = [(i, j) for i, j in assign.items() if j >= 0]; k = len(con)
    if k == 0: return -1.0
    mg = B['mg']; Lc = max(B['size'], 1e-3); mup = B['mu'] / np.sqrt(2); fref = 4 * mg / B['mu']
    cc = np.array([B['R'][j]['c'] for _, j in con]); nn = np.array([B['R'][j]['n'] for _, j in con]); TT = np.array([B['R'][j]['T'] for _, j in con])
    W = np.concatenate([np.concatenate([-nn, np.cross(cc, -nn) / Lc], 1)[:, :, None],
                        np.stack([np.concatenate([TT[:, :, t], np.cross(cc, TT[:, :, t]) / Lc], 1) for t in range(2)], 2)], 2)   # (k, 6, 3)
    ns = 12; nv = 1 + ns * 3 * k; c = np.zeros(nv); c[0] = -1.0
    A_eq = np.zeros((6 * ns, nv)); b_eq = np.zeros(6 * ns); A_ub = []; b_ub = []
    g6 = np.r_[B['grav'], 0, 0, 0]
    for s in range(ns):
        q, sg = s // 2, (1 if s % 2 == 0 else -1); off = 1 + 3 * k * s
        for a in range(k):
            for b in range(3): A_eq[6 * s:6 * s + 6, off + 3 * a + b] = W[a, :, b]
        A_eq[6 * s + q, 0] = sg * mg; b_eq[6 * s:6 * s + 6] = -g6      # contacts + gravity + t d = 0
        for a in range(k):
            for t in (1, 2):
                for sg2 in (1, -1):
                    row = np.zeros(nv); row[off + 3 * a + t] = sg2; row[off + 3 * a] = -mup; A_ub.append(row); b_ub.append(0.0)
    bounds = [(-1.0, 10.0)] + [(0, fref), (None, None), (None, None)] * (ns * k)
    r = linprog(c, A_ub=np.array(A_ub), b_ub=np.array(b_ub), A_eq=A_eq, b_eq=b_eq, bounds=bounds, method='highs')
    return float(r.x[0]) if r.status == 0 else -1.0


def rank_key(B):
    tol = SLACK_TOL * B['mg'] * 100
    if RANK == 'margin': return lambda z: (z['slack'] > tol, -round(z['margin'], 3), z['obj'])
    if RANK == 'cost_m': return lambda z: (z['slack'] > tol, z['margin'] < MARGIN_MIN, z['obj'])
    return lambda z: (z['slack'] > tol, z['obj'])


def candidates(B, top=8, m_first=M_FIRST, dist=DIST, log=None, must_all=False):
    """deterministic conditional roundings: list of dict(c, pts, nrm, onset, slack, obj, assign, first).
    must_all: every slot has to make contact (the 'all-slot' family; default: the LP chooses the free slots)."""
    t0 = time.perf_counter(); H = HeldLP(B, dist); t_build = time.perf_counter() - t0
    must = tuple(range(H.Sn)) if must_all else ()
    root = H.solve({}, must)
    if root is None: return [], dict(build_s=t_build, n_lp=H.n_solve, lp_s=H.t_solve, pairs=H.M)
    # first-commitment branches: root activity (desc), then reduced cost (asc); spatially distinct per slot
    order = sorted(range(H.M), key=lambda k: (-root['a'][k] if root['a'][k] > ACT_MIN else 0.0, root['rc'][k] if root['a'][k] <= ACT_MIN else 0.0))
    firsts = []; div = 2 * B['h']
    for k in order:
        i, j = H.pairs[k]; p = B['R'][j]['c_body']
        if any(i == i2 and np.linalg.norm(p - B['R'][j2]['c_body']) < div for i2, j2 in firsts): continue
        firsts.append((i, int(j)))
        if len(firsts) >= m_first: break
    outs = []
    for (i, j) in firsts:
        res = complete(H, {i: j}, must)
        if res is None: continue
        fx, r = res; con = [s for s in range(H.Sn) if fx[s] >= 0]
        if len(con) < 2: continue
        outs.append(dict(assign=fx, slack=r['slack'], obj=r['obj'], first=(i, j)))
    for z in outs: z['margin'] = margin(B, z['assign'])
    outs.sort(key=rank_key(B))
    keep = []
    for z in outs:
        if any(set(k['assign'].items()) == set(z['assign'].items()) or
               (all((k['assign'][s] >= 0) == (z['assign'][s] >= 0) for s in range(H.Sn)) and
                all(np.linalg.norm(B['R'][k['assign'][s]]['c_body'] - B['R'][z['assign'][s]]['c_body']) < div for s in range(H.Sn) if z['assign'][s] >= 0))
               for k in keep): continue
        keep.append(z)
        if len(keep) >= top: break
    N, Sn, Pn = B['N'], H.Sn, H.Pn; out = []
    for z in keep:
        con = [s for s in range(Sn) if z['assign'][s] >= 0]
        kc = int(max(B['reach'][s, z['assign'][s]] for s in con)); kc = min(max(kc, 1), N - 4)
        c = np.full((N, Sn), Pn, int); pts = np.zeros((Sn, 3)); nrm = np.zeros((Sn, 3))
        for s in con:
            j = z['assign'][s]; c[kc:, s] = j; pts[s] = B['R'][j]['c_body']; nrm[s] = B['R'][j]['n']
        out.append(dict(z, c=c, pts=pts, nrm=nrm, onset=kc))
    info = dict(build_s=round(t_build, 2), n_lp=H.n_solve, lp_s=round(H.t_solve, 2), pairs=H.M, patches=Pn, n_first=len(firsts),
                n_complete=len(outs), n_out=len(out), root_slack=root['slack'], root_nnz=int((root['a'] > ACT_MIN).sum()), wall=round(time.perf_counter() - t0, 2))
    return out, info


if __name__ == '__main__':
    import argparse
    os.environ.setdefault('JAX_PLATFORMS', 'cpu')
    ap = argparse.ArgumentParser(); ap.add_argument('task'); ap.add_argument('--top', type=int, default=8); ap.add_argument('--kin', type=int, default=2000)
    a = ap.parse_args()
    from scene import Scene, load_task
    from kin import Kin
    nm, _, sd = a.task.partition(':'); t0 = time.time()
    S = Scene(load_task(nm, int(sd or 0))); K_ = Kin(S, a.kin); t1 = time.time(); B = build_patch(S, K_); t2 = time.time()
    print(f'{nm}:{sd} slots {len(B["slots"])} patches {len(B["R"])} spacing {1e3 * B["h"]:.1f} mm eps {1e3 * B["eps"]:.1f} mm k_lift {B["k_lift"]} '
          f'excluded pair fraction {np.mean([v.mean() for v in B["EX"].values()]):.2f}  scene+kin {t1 - t0:.1f} s build {t2 - t1:.1f} s', flush=True)
    C, info = candidates(B, a.top); print('info', info)
    m = S.m
    for z in C:
        print(f"  margin {z['margin']:.3f} slack {z['slack']:.2e} obj {z['obj']:.3f} onset {z['onset']} first {z['first']} ",
              ' | '.join(f"{m.geom(B['slots'][s]).name or B['slots'][s]}: " + (f"p {np.round(1e3 * z['pts'][s], 0).tolist()} n {np.round(z['nrm'][s], 2).tolist()} r{B['reach'][s, z['assign'][s]]}" if z['assign'][s] >= 0 else 'free') for s in range(len(B['slots']))))


def static_grasp_target(AM, assign, nreg, q_tgt, w=0.0, ncos=0.7, max_iter=200):
    """AbstractModel.static_grasp (same constraints, same acceptance) with the committed points as initial guess (Kabsch fit
    of the slots' reach centres onto the core targets q_tgt = p + r n, body frame) and, if w > 0, a soft target term
    w x |core (object frame) - q_tgt|^2 for the assigned slots."""
    import casadi as ca
    from scipy.spatial.transform import Rotation
    import abstract as A
    o = AM.o; R0o = Rotation.from_quat(np.roll(o['start'][3:], -1)).as_matrix(); P0 = ca.DM(o['start'][:3]); Ro = ca.DM(R0o)
    opti = ca.Opti(); bp = opti.variable(3); br = opti.variable(3); C = [opti.variable(3) for _ in AM.slots]
    Rb = A._rodrigues(br) @ ca.DM(AM.B0R); J = 0
    mg = 9.81 * o['mass']; mu = min(float(AM.m.geom_friction[g][0]) for g in o['geoms']) / (1 + A.MARGIN)
    ftot = ca.DM([0, 0, -mg]); tq = ca.DM.zeros(3); cw = P0 + Ro @ ca.DM(o['com'])
    opti.subject_to(opti.bounded(AM.bp_lo, bp, AM.bp_hi)); opti.subject_to(opti.bounded(AM.br_lo, br, AM.br_hi))
    for i, g in enumerate(AM.slots):
        mu_, U, lo, hi = AM.reach[g]; opti.subject_to(opti.bounded(lo, ca.DM(U) @ (C[i] - mu_), hi))
        pw = bp + Rb @ C[i]; r = AM.rad[g]; opti.subject_to(AM.sdf_env(pw)[0] >= r); d_, gd = AM.sdf_obj(pw, P0, Ro)
        if assign[i]:
            opti.subject_to(d_ == r); n = gd / ca.sqrt(ca.sumsqr(gd) + 1e-12); opti.subject_to(ca.dot(n, Ro @ ca.DM(nreg[i])) >= ncos)
            f = opti.variable(3); fn = -ca.dot(f, n); t1, t2 = A._tangents(n); opti.subject_to(fn >= A.FN_MIN * mg)
            for tt in (t1, t2): opti.subject_to(opti.bounded(-mu * fn, ca.dot(f, tt), mu * fn))
            ftot = ftot + f; tq = tq + ca.cross(pw - r * n - cw, f); J += 1e-3 * ca.sumsqr(f) / mg ** 2
            if w > 0: J += w * ca.sumsqr(Ro.T @ (pw - P0) - ca.DM(q_tgt[i]))
        else: opti.subject_to(d_ >= r + A.CLEAR)
        J += ca.sumsqr(C[i] - mu_)
    J += A.W_BROT * ca.sumsqr(br)
    for a, b, v in AM.rigid: opti.subject_to(C[a] - C[b] == v)
    opti.subject_to(ftot / mg == 0); opti.subject_to(tq / (mg * 0.05) == 0)
    opti.minimize(J)
    # initial guess: rigid fit of the contact slots' reach centres onto the world core targets
    con = [i for i in range(len(AM.slots)) if assign[i]]; p0 = np.asarray(o['start'][:3])
    A_ = np.array([AM.reach[AM.slots[i]][0] for i in con]); W_ = np.array([p0 + R0o @ q_tgt[i] for i in con])
    ca_, cw_ = A_.mean(0), W_.mean(0); Hm = (A_ - ca_).T @ (W_ - cw_); U_, _, Vt = np.linalg.svd(Hm); Dg = np.diag([1, 1, np.sign(np.linalg.det(Vt.T @ U_.T))])
    Rg = Vt.T @ Dg @ U_.T; tg = cw_ - Rg @ ca_
    rv = (Rotation.from_matrix(Rg) * Rotation.from_matrix(AM.B0R).inv()).as_rotvec()
    opti.set_initial(bp, np.clip(tg, AM.bp_lo, AM.bp_hi)); opti.set_initial(br, np.clip(rv, AM.br_lo, AM.br_hi))
    for i, g in enumerate(AM.slots):
        opti.set_initial(C[i], Rg.T @ (p0 + R0o @ q_tgt[i] - tg) if assign[i] else AM.reach[g][0])
    opti.solver('ipopt', {'print_time': 0}, {'max_iter': max_iter, 'print_level': 0, 'tol': 1e-6, 'constr_viol_tol': 1e-6})
    try: sol = opti.solve(); ok = True
    except RuntimeError: sol = opti.debug; ok = False
    return ok, np.array(sol.value(bp)).ravel(), np.array(sol.value(br)).ravel(), np.array([np.array(sol.value(c)).ravel() for c in C])
