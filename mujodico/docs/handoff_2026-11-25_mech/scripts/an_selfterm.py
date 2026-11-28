"""D-1 (HANDOFF_staged_exploration.md section 6): anatomy of IP self-termination in the FIRST exploration (offline, MuJoCo
kinematics only, no JAX compile; run from the repo root).

For every first exploration (leading run of 'ip' records with increasing 'it', as an_trace.py / an_geo.py) that ENDED with IP
status 5 (resto_failed) or 6 (step_error): stats of the last 40 ippas trace rows (delta_w, alpha_pr, ls, inf_pr, inf_du) and
the geometry class at the last HEALTHY iterate.

Degradation onset (trace row) = start of the FINAL contiguous block of restoration-mode rows (mode == 1), moved earlier over
the contiguous block of regular-mode rows directly before it whose primal step is stalled (alpha_pr < 0.01); if the run has
no terminal restoration block, the start of the terminal stalled block (or the last row).  Healthy iterate = the last ip
record (5-iteration read-out grid) with it < onset.

Geometry per record (an_geo.py feat/look/summ, copied): straddle = TRUE-normal opposition >= 0.3 at the stage of closest
two-jaw approach with both jaw gaps < 6 mm; min pad gap over all stages and the 4 pad spheres; max cube tilt (deg) and max 3D
cube displacement from x_0 (mm) over stages; total lifted pad normal force (max over stages); jaw collapse (both < 10 mm).

Classes (precedence S-c, S-a, S-b, other):
  S-c  degradation onset < 60 (the IP's trouble starts in the initial phase; note 'endC' = end iteration < 60 as well)
  S-a  a straddle formed at or before the healthy iterate
  S-b  no straddle before the healthy iterate, and at the healthy iterate min gap < -1 mm or tilt > 5 deg or shift > 10 mm
  other  anything else (described by the geometry columns)
usage: an_selfterm.py [out.txt]"""
import sys, os, pickle, collections
os.environ['JAX_PLATFORMS'] = 'cpu'
H = 'mujodico/docs'
for d in ('handoff_2026-11-23_bench/scripts', 'handoff_2026-11-24_pace/scripts', 'handoff_2026-11-22/scripts', 'handoff_2026-11-14/followup/scripts', 'handoff_2026-11-25_mech/scripts'):
    sys.path.insert(0, os.path.join(H, d))
import numpy as np, mujoco
import bench_tasks as T
import mech_tasks  # noqa
R = os.path.join(H, 'handoff_2026-11-25_mech/results')
OUT = sys.argv[1] if len(sys.argv) > 1 else os.path.join(R, 'se/d1_selfterm.txt')
LABELS = [('GW1', 'rg'), ('GH1', 'rg'), ('CW1', 'dg'), ('CW15', 'dg'), ('CT0', 'dg')]
NAME = 'GripperCubeLift'
STAT = {0: 'cont', 1: 'succ', 2: 'acc', 3: 'maxit', 4: 'infeas', 5: 'resto', 6: 'step', 7: 'user'}
PADS = ('pad0', 'pad1', 'padr0', 'padr1'); PR = 0.006; Hh = 0.025

def feat(pl):
    c = np.clip(pl, -Hh, Hh); v = pl - c; d = np.linalg.norm(v)
    if d < 1e-12:
        i = int(np.argmax(np.abs(pl))); n = np.zeros(3); n[i] = np.sign(pl[i]); return -(Hh - abs(pl[i])) - PR, n
    return d - PR, v / d

lines = []
def out(s=''):
    print(s, flush=True); lines.append(s)

TASK = {}
def geo(seed, X, W):
    if seed not in TASK:
        t = T.TASKS[NAME](seed); m = t.model
        TASK[seed] = (t, m, mujoco.MjData(m), [m.geom(n).id for n in PADS], m.body('cubeA').id, T._qpos_adr(m, 'cubeA'),
                      T._qpos_adr(m, 'jl'), T._qpos_adr(m, 'jr'))
    t, m, d, gid, bid, a, jl, jr = TASK[seed]
    X = np.asarray(X); W = np.asarray(W); nq = m.nq; nu = m.nu
    best = None; gmin = 1e9; tilt = 0.; shift = 0.; fmax = 0.
    for k in range(X.shape[0] - 1):
        d.qpos[:] = X[k, :nq]; mujoco.mj_kinematics(m, d)
        Rc = d.xmat[bid].reshape(3, 3); pc = d.xpos[bid]
        fs = [feat(Rc.T @ (d.geom_xpos[g] - pc)) for g in gid]
        gaps = [f[0] for f in fs]; nrm = [Rc @ f[1] for f in fs]
        gmin = min(gmin, min(gaps)); tilt = max(tilt, np.degrees(np.arccos(np.clip(Rc[2, 2], -1, 1))))
        shift = max(shift, np.linalg.norm(pc - t.x_0[a:a + 3]))
        fmax = max(fmax, float(W[k, nu:].reshape(-1, 4)[12:16].sum()))
        gL, gR = min(gaps[0:2]), min(gaps[2:4])
        if best is None or max(gL, gR) < best[0]:
            iL = int(np.argmin(gaps[0:2])); iR = 2 + int(np.argmin(gaps[2:4]))
            best = (max(gL, gR), gL, gR, -float(nrm[iL] @ nrm[iR]))
    _, gL, gR, opp = best
    qL, qR = X[-2, jl], X[-2, jr]
    return dict(strad=bool(opp >= 0.3 and max(gL, gR) < 0.006), opp=opp, gL=1e3 * gL, gR=1e3 * gR, gmin=1e3 * gmin, tilt=tilt,
                shift=1e3 * shift, F=fmax, coll=bool(max(qL, qR) < 0.010))

def onset_of(tr):
    n = len(tr); mode = tr[:, 1]; a = tr[:, 9]
    if mode[-1] == 1:
        k = n - 1
        while k > 0 and mode[k - 1] == 1: k -= 1
    else:
        k = n
    while k > 0 and mode[k - 1] == 0 and a[k - 1] < 0.01: k -= 1
    return min(k, n - 1)

runs = []; allr = collections.defaultdict(list)
for lab, dd in LABELS:
    for seed in range(20):
        p = os.path.join(R, dd, f'{lab}_{seed}.pkl')
        if not os.path.exists(p): continue
        recs = [r for r in pickle.load(open(p, 'rb')) if r['kind'] == 'ip']
        first = []
        for r in recs:
            if first and int(r['it']) <= int(first[-1]['it']): break
            first.append(r)
        if 'tr' not in first[-1]: continue
        st = int(first[-1].get('status', -1)); itE = int(first[-1]['it'])
        G = [(int(r['it']), geo(seed, r['X'], r['W'])) for r in first]
        it1 = next((it for it, g in G if g['strad']), None)
        allr[lab].append(dict(seed=seed, st=st, itE=itE, it1=it1, strad_end=G[-1][1]['strad']))
        if st not in (5, 6): continue
        tr = np.asarray(first[-1]['tr']); t40 = tr[-40:]
        on = onset_of(tr); it_on = int(tr[on, 0])
        hk = max([i for i, (it, g) in enumerate(G) if it < it_on] or [0]); itH, gH = G[hk]
        gE = G[-1][1]
        it1H = next((it for it, g in G[:hk + 1] if g['strad']), None)
        F1 = next((g['F'] for it, g in G if g['strad']), None)
        # restoration episodes before the terminal one
        m = tr[:, 1]; nep = int(((m[1:] == 1) & (m[:-1] == 0)).sum() + (m[0] == 1))
        pre = tr[max(0, on - 20):on]; ipr_pre = float(np.median(pre[:, 3])) if len(pre) else np.nan
        if it_on < 60: cls = 'S-c'
        elif it1H is not None: cls = 'S-a'
        elif gH['gmin'] < -1 or gH['tilt'] > 5 or gH['shift'] > 10: cls = 'S-b'
        else: cls = 'other'
        note = []
        if itE < 60: note.append('endC')
        if it1 is not None and it1H is None: note.append(f'strad-only-after-onset@{it1}')
        if gH['opp'] < -0.5: note.append('same-side')
        elif abs(gH['opp']) < 0.3: note.append('adjacent')
        if max(gH['gL'], gH['gR']) > 10: note.append('jaw-far')
        if gH['coll']: note.append('collapsed')
        if cls == 'S-a': note.append('F-rising' if gH['F'] > F1 else 'F-not-rising')
        if cls == 'S-b': note.append(','.join(k for k, v in (('pen', gH['gmin'] < -1), ('tilt', gH['tilt'] > 5), ('shift', gH['shift'] > 10)) if v))
        runs.append(dict(note=' '.join(note), a_pre=float(np.median(pre[:, 9])) if len(pre) else np.nan,
                         ls_pre=float(pre[:, 11].mean()) if len(pre) else np.nan, lab=lab, seed=seed, st=st, itE=itE, it1=it1, it1H=it1H, on=it_on, itH=itH, cls=cls, gH=gH, gE=gE, F1=F1,
                         dw_med=float(np.median(t40[:, 7])), dw_max=float(t40[:, 7].max()), a_med=float(np.median(t40[:, 9])),
                         a_lt=float((t40[:, 9] < 0.01).mean()), ls_mean=float(t40[:, 11].mean()), ls_max=int(t40[:, 11].max()),
                         nres40=int((t40[:, 1] == 1).sum()), nep=nep, ipr_pre=ipr_pre, ipr_on=float(tr[on, 3]),
                         ipr_end=float(tr[-1, 3]), idu_pre=float(np.median(pre[:, 4])) if len(pre) else np.nan, idu_end=float(tr[-1, 4]),
                         dw_pre=float(np.median(pre[:, 7])) if len(pre) else np.nan))

out('D-1 anatomy of IP self-termination, first explorations, GripperCubeLift seeds 0-19 (an_selfterm.py; see docstring for definitions)')
out('onset = start of terminal restoration block, extended back over stalled (alpha_pr<0.01) regular rows; H = last ip record before onset')
out('last-40 stats: dw = delta_w median/max, a = alpha_pr median, a<.01 = share of rows, ls = backtracks mean/max, res = restoration rows; '
    'pre = median of the 20 rows before onset')
out('aPre/lsPre = alpha_pr median / backtracks mean over the 20 rows before onset')
out('geometry at H: strad, opp, gaps L/R (mm), gmin = min pad gap all stages (mm), tilt (deg), shift (mm), F = pad force sum; FE = F at end record')
out()
hdr = (f"{'lab':5s} {'s':>2s} {'st':5s} {'itE':>3s} {'on':>3s} {'H':>3s} {'1stS':>4s} {'cls':5s} | {'dw_med':>7s} {'dw_max':>8s} {'a_med':>6s} {'a<.01':>5s} "
       f"{'ls':>5s} {'lsmx':>4s} {'res':>3s} {'ep':>2s} | {'iprPre':>7s} {'iprOn':>7s} {'iprEnd':>7s} {'iduPre':>8s} {'iduEnd':>8s} {'dwPre':>7s} {'aPre':>5s} {'lsPre':>5s} | "
       f"{'sH':>2s} {'oppH':>5s} {'gL':>6s} {'gR':>6s} {'gmin':>6s} {'tilt':>5s} {'shift':>5s} {'F1':>6s} {'FH':>6s} {'FE':>7s} {'sE':>2s} {'coll':>4s} note")
out(hdr); out('-' * len(hdr))
for r in runs:
    g, e = r['gH'], r['gE']
    out(f"{r['lab']:5s} {r['seed']:2d} {STAT[r['st']]:5s} {r['itE']:3d} {r['on']:3d} {r['itH']:3d} {str(r['it1']) if r['it1'] is not None else '-':>4s} {r['cls']:5s} | "
        f"{r['dw_med']:7.3g} {r['dw_max']:8.3g} {r['a_med']:6.3f} {r['a_lt']:5.2f} {r['ls_mean']:5.1f} {r['ls_max']:4d} {r['nres40']:3d} {r['nep']:2d} | "
        f"{r['ipr_pre']:7.3g} {r['ipr_on']:7.3g} {r['ipr_end']:7.3g} {r['idu_pre']:8.3g} {r['idu_end']:8.3g} {r['dw_pre']:7.3g} {r['a_pre']:5.3f} {r['ls_pre']:5.1f} | "
        f"{int(g['strad']):2d} {g['opp']:5.2f} {g['gL']:6.1f} {g['gR']:6.1f} {g['gmin']:6.1f} {g['tilt']:5.1f} {g['shift']:5.1f} "
        f"{(r['F1'] if r['F1'] is not None else float('nan')):6.3g} {g['F']:6.3g} {e['F']:7.3g} {int(e['strad']):2d} {int(e['coll']):4d} {r['note']}")
out()
out('Per label: class counts among status-5/6 explorations; straddle bookkeeping over ALL first explorations')
for lab, _ in LABELS:
    A = allr.get(lab, []); F = [r for r in runs if r['lab'] == lab]
    if not A: continue
    c = collections.Counter(r['cls'] for r in F)
    ever = [r for r in A if r['it1'] is not None]; lost = [r for r in ever if not r['strad_end']]
    lostH = [r for r in F if r['it1H'] is not None and not r['gH']['strad']]
    gapF = [r['on'] - r['it1H'] for r in F if r['it1H'] is not None]
    out(f"{lab:5s}: runs {len(A)}, IP-stopped {len(F)} | S-a {c['S-a']} S-b {c['S-b']} S-c {c['S-c']} other {c['other']} | straddle ever {len(ever)}, "
        f"at end {sum(r['strad_end'] for r in A)}, lost before end {len(lost)} (seeds {[r['seed'] for r in lost]}; of them IP-stopped "
        f"{sum(r['st'] in (5, 6) for r in lost)}) | IP-stopped runs already unstraddled at H: {len(lostH)} | "
        f"S-a: first straddle it {[r['it1H'] for r in F if r['it1H'] is not None]} -> onset {[r['on'] for r in F if r['it1H'] is not None]} -> end it "
        f"{[r['itE'] for r in F if r['it1H'] is not None]}, straddle-to-onset lag median {np.median(gapF) if gapF else float('nan'):.0f}")
    for r in lost:
        out(f"       lost: seed {r['seed']:2d} first straddle {r['it1']} end {r['itE']} status {STAT.get(r['st'], r['st'])}")
os.makedirs(os.path.dirname(OUT), exist_ok=True)
open(OUT, 'w').write('\n'.join(lines) + '\n')
