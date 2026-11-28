"""Hand-off class vs outcome for full-solver arms: usage xtab.py <label> ...  (run from repo root)"""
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
def cls(t, m, d, X):
    nq = m.nq; gid = [m.geom(n).id for n in PADS]; bid = m.body('cubeA').id; w = T._qpos_adr(m, 'wx')
    best = None
    for k in range(X.shape[0] - 1):
        d.qpos[:] = X[k, :nq]; mujoco.mj_kinematics(m, d)
        Rc = d.xmat[bid].reshape(3, 3); pc = d.xpos[bid]
        fs = [feat(Rc.T @ (d.geom_xpos[g] - pc)) for g in gid]
        gL = min(fs[0][0], fs[1][0]); gR = min(fs[2][0], fs[3][0])
        iL = int(np.argmin([fs[0][0], fs[1][0]])); iR = 2 + int(np.argmin([fs[2][0], fs[3][0]]))
        opp = -float((Rc @ fs[iL][1]) @ (Rc @ fs[iR][1]))
        if best is None or max(gL, gR) < best[0]:
            best = (max(gL, gR), opp, X[k, w + 2], k)
    return best
for lab in sys.argv[1:]:
    rows = {}
    for f in glob.glob(f'{R}/logs/log_{lab}_*.txt'):
        for l in open(f):
            if l.startswith('{'):
                try: r = json.loads(l)
                except Exception: continue
                if 'true_ok' in r: rows[r['seed']] = r
    tab = []
    for seed, r in sorted(rows.items()):
        p = f'{R}/{lab}_{seed}.pkl'
        if not os.path.exists(p): continue
        recs = pickle.load(open(p, 'rb'))
        ip = [q for q in recs if q['kind'] == 'ip']; first = []
        for q in ip:
            if first and int(q['it']) <= int(first[-1]['it']): break
            first.append(q)
        pb = [q for q in recs if q['kind'] == 'pb']
        t = T.TASKS[r['task']](seed); m = t.model; d = mujoco.MjData(m)
        src = pb[0] if pb else first[-1]
        g, opp, wz, k = cls(t, m, d, np.asarray(src['X']))
        strad = bool(opp >= 0.3 and g < 0.006)
        ev = r.get('events') or []
        hf = next((e[1] for e in ev if e[0] == 'handoff-from'), 'incumbent')
        ho = next((e for e in ev if str(e[0]).startswith('handoff-')and e[0] != 'handoff-from'), None)
        tab.append((seed, strad, round(opp, 2), round(1e3 * wz), int(src['it']), hf, ho[0] if ho else None, ho[1] if ho else None, bool(r['true_ok']), round(r['true_goal'], 3)))
        print(lab, f's{seed:2d}', 'handed', 'STRAD' if strad else 'other', f'opp {opp:5.2f} wz {1e3*wz:5.1f} src it {int(src["it"])} ({"plan-best" if pb else "last iterate"}) hf {hf} {ho[0] if ho else None}@{ho[1] if ho else None} ->', 'OK' if r['true_ok'] else f'miss {r["true_goal"]:.3f}', flush=True)
    S = [x for x in tab if x[1]]; O = [x for x in tab if not x[1]]
    print(f'== {lab}: n {len(tab)} solved {sum(x[8] for x in tab)} | straddle handed off {len(S)}: solved {sum(x[8] for x in S)}, lifted (r<0.3) {sum(x[9] < 0.3 for x in S)} | other {len(O)}: solved {sum(x[8] for x in O)}'
          f' | straddles with wrist z < 62 mm: {sum(1 for x in S if x[3] < 62)} solved {sum(x[8] for x in S if x[3] < 62)}; >= 62 mm: {sum(1 for x in S if x[3] >= 62)} solved {sum(x[8] for x in S if x[3] >= 62)}')
