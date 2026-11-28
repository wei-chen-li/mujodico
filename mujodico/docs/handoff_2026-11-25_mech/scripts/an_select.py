"""Replay of hand-off SELECTION rules on first-exploration dumps (2026-11-26): which read-out iterate would each rule hand to
LFDDP, and is it a straddle (true normals, opp >= 0.3, both gaps < 6 mm)?  Rules use only the solver's own plan metric p and
true-law read-out r of each read-out iterate.  usage (repo root): an_select.py <label> [<label> ...]   (dumps in results/rg)"""
import sys, os, pickle, json, glob
os.environ['JAX_PLATFORMS'] = 'cpu'
H = 'mujodico/docs'
for d in ('handoff_2026-11-23_bench/scripts', 'handoff_2026-11-24_pace/scripts', 'handoff_2026-11-22/scripts', 'handoff_2026-11-14/followup/scripts', 'handoff_2026-11-25_mech/scripts'):
    sys.path.insert(0, os.path.join(H, d))
import numpy as np, mujoco
import bench_tasks as T
import mech_tasks  # noqa
R = H + '/handoff_2026-11-25_mech/results/rg'
PADS = ('pad0', 'pad1', 'padr0', 'padr1'); PR = 0.006; Hh = 0.025
def feat(pl):
    c = np.clip(pl, -Hh, Hh); v = pl - c; d = np.linalg.norm(v)
    if d < 1e-12:
        i = int(np.argmax(np.abs(pl))); n = np.zeros(3); n[i] = np.sign(pl[i]); return -(Hh - abs(pl[i])) - PR, n
    return d - PR, v / d
def strad(m, d, X):
    nq = m.nq; gid = [m.geom(n).id for n in PADS]; bid = m.body('cubeA').id
    best = None
    for k in range(X.shape[0] - 1):
        d.qpos[:] = X[k, :nq]; mujoco.mj_kinematics(m, d)
        Rc = d.xmat[bid].reshape(3, 3); pc = d.xpos[bid]
        fs = [feat(Rc.T @ (d.geom_xpos[g] - pc)) for g in gid]
        gL = min(fs[0][0], fs[1][0]); gR = min(fs[2][0], fs[3][0])
        iL = int(np.argmin([fs[0][0], fs[1][0]])); iR = 2 + int(np.argmin([fs[2][0], fs[3][0]]))
        opp = -float((Rc @ fs[iL][1]) @ (Rc @ fs[iR][1]))
        if best is None or max(gL, gR) < best[0]: best = (max(gL, gR), opp)
    return bool(best[1] >= 0.3 and best[0] < 0.006)
def rules(S):
    """S = [(it, p, r, strad)] -> {rule: index}"""
    P = np.array([s[1] for s in S]); Rr = np.array([s[2] for s in S]); n = len(S)
    out = {'R0 last': n - 1}
    pm = P.min(); out['R1 plan-best (as run)'] = int(np.where(P <= 1.005 * pm)[0][-1])
    run = np.minimum.accumulate(P)
    healthy = np.where(P <= 1.01 * run)[0]            # not yet degraded: within 1% of the running minimum
    out['R2 last healthy'] = int(healthy[-1])
    out['R3 plan-best if p dropped 3%, else last healthy'] = out['R1 plan-best (as run)'] if pm < 0.97 * P[0] else out['R2 last healthy']
    # R4: the last iterate before the first degradation (p rises 3% above its running minimum), i.e. the end of the first healthy stretch
    bad = np.where(P > 1.03 * run)[0]
    out['R4 last before first 3% rise'] = int(bad[0] - 1) if len(bad) else n - 1
    rr = np.minimum.accumulate(Rr)
    ok = np.where((P <= 1.01 * run) & (Rr <= 1.02 * rr))[0]   # plan AND true read-out both within their running minima
    out['R5 last with p and r both healthy'] = int(ok[-1]) if len(ok) else n - 1
    return out
tot = {}
for lab in sys.argv[1:]:
    agg = {}; n_ever = 0; n = 0
    for p in sorted(glob.glob(f'{R}/{lab}_*.pkl')):
        seed = int(p.split('_')[-1].split('.')[0])
        if seed >= 20: continue
        recs = [q for q in pickle.load(open(p, 'rb')) if q['kind'] == 'ip']; first = []
        for q in recs:
            if first and int(q['it']) <= int(first[-1]['it']): break
            first.append(q)
        if len(first) < 3: continue
        t = T.TASKS['GripperCubeLift'](seed); m = t.model; d = mujoco.MjData(m)
        S = [(int(q['it']), float(q['p']), float(q['r']), strad(m, d, np.asarray(q['X']))) for q in first]
        ever = any(s[3] for s in S); n += 1; n_ever += ever
        for k, i in rules(S).items():
            a = agg.setdefault(k, [0, 0]); a[0] += S[i][3]; a[1] += (S[i][3] and ever)
    print(f'== {lab}: runs {n}, straddle ever {n_ever} | straddle handed off by rule: ' + ' | '.join(f'{k}: {v[0]}' for k, v in agg.items()), flush=True)
    for k, v in agg.items():
        t_ = tot.setdefault(k, [0, 0, 0]); t_[0] += v[0]; t_[1] += n_ever; t_[2] += n
print('== pooled: ' + ' | '.join(f'{k}: {v[0]} of {v[1]} ever ({v[2]} runs)' for k, v in tot.items()))
