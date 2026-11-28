"""Offline stall geometry of first-exploration dumps (2026-11-26, section 15; MuJoCo kinematics only, no JAX compile): per seed the
stage of closest two-jaw approach, nearest cube feature of each pad sphere (F+-x/y face, Ev vertical edge, Et top edge, top, in),
true-normal opposition, jaw-axis misalignment psi, jaw openings and their slack to the cube's projected width, IP trace stats;
summary line = straddles (true normals, opp >= 0.3, gaps < 6 mm) ever / at end, split by |psi0|, jaw collapses, yaw motion.
Run from the repo root.  usage: an_geo.py <dir> <label> <Task> [seeds a:b] [--prof seed]"""
import sys, os, pickle, json
os.environ['JAX_PLATFORMS'] = 'cpu'
H = 'mujodico/docs'
for d in ('handoff_2026-11-23_bench/scripts', 'handoff_2026-11-24_pace/scripts', 'handoff_2026-11-22/scripts', 'handoff_2026-11-14/followup/scripts', 'handoff_2026-11-25_mech/scripts'):
    sys.path.insert(0, os.path.join(H, d))
import numpy as np, mujoco
import bench_tasks as T
import mech_tasks  # noqa
D, lab, name = sys.argv[1:4]
a_, b_ = (int(v) for v in (sys.argv[4] if len(sys.argv) > 4 and ':' in sys.argv[4] else '0:20').split(':'))
prof_seed = int(sys.argv[sys.argv.index('--prof') + 1]) if '--prof' in sys.argv else None
CAP = 'Capsule' in name
PADS = ('pad0', 'pad1', 'padr0', 'padr1'); PR = 0.006; Hh = 0.025
def feat(pl):
    """sphere centre in cube frame -> gap (m), feature label, outward normal (cube frame)"""
    if CAP:
        hl = 0.015; c = np.array([0, 0, np.clip(pl[2], -hl, hl)]); v = pl - c; d = np.linalg.norm(v)
        return d - 0.025 - PR, ('cyl' if abs(pl[2]) <= hl else 'cap'), v / d
    c = np.clip(pl, -Hh, Hh); v = pl - c; d = np.linalg.norm(v)
    cl = np.abs(pl) > Hh
    if d < 1e-12:   # inside
        i = int(np.argmax(np.abs(pl))); n = np.zeros(3); n[i] = np.sign(pl[i]); return -(Hh - abs(pl[i])) - PR, 'in', n
    n = v / d
    k = int(cl.sum())
    if k == 1:
        i = int(np.argmax(cl)); lab_ = 'top' if (i == 2 and pl[2] > 0) else ('bot' if i == 2 else 'F' + '+-'[int(pl[i] < 0)] + 'xy'[i])
    elif k == 2:
        lab_ = 'Ev' if not cl[2] else ('Et' if pl[2] > 0 else 'Eb')
    else:
        lab_ = 'C' + ('t' if pl[2] > 0 else 'b')
    return d - PR, lab_, n
rows = []
for seed in range(a_, b_):
    p = os.path.join(D, f'{lab}_{seed}.pkl')
    if not os.path.exists(p): continue
    recs = [r for r in pickle.load(open(p, 'rb')) if r['kind'] == 'ip']
    first = []
    for r in recs:
        if first and int(r['it']) <= int(first[-1]['it']): break
        first.append(r)
    t = T.TASKS[name](seed); m = t.model; d = mujoco.MjData(m); nq = m.nq; nu = m.nu
    qa = T._qpos_adr; a = qa(m, 'cubeA'); w = qa(m, 'wx'); jl = qa(m, 'jl'); jr = qa(m, 'jr')
    gid = [m.geom(n).id for n in PADS]; bid = m.body('cubeA').id
    def look(X, W, verbose=False):
        out = []
        for k in range(X.shape[0] - 1):
            d.qpos[:] = X[k, :nq]; mujoco.mj_kinematics(m, d)
            Rc = d.xmat[bid].reshape(3, 3); pc = d.xpos[bid]
            fs = [feat(Rc.T @ (d.geom_xpos[g] - pc)) for g in gid]
            yawc = np.arctan2(Rc[1, 0], Rc[0, 0]); yw = X[k, w + 5]
            psi = (yw - yawc + np.pi / 4) % (np.pi / 2) - np.pi / 4          # jaw axis vs cube faces, in (-45, 45] deg
            ja = np.array([-np.sin(yw), np.cos(yw)]); jb = np.array([np.cos(yw), np.sin(yw)])   # jaw axis (gripper y), gripper x
            rel = pc[:2] - X[k, w:w + 2]
            ca, cb = rel @ ja, rel @ jb
            wa = Hh * (abs(np.cos(psi)) + abs(np.sin(psi))) if not CAP else 0.025
            qL, qR = X[k, jl], X[k, jr]
            sL = qL - (ca + wa); sR = qR - (wa - ca)        # clearance of each pad's inner surface beyond the object's projected extent
            cf = W[k, nu:nu + 4 * ((W.shape[1] - nu) // 4)].reshape(-1, 4)[12:16].sum(1)
            out.append(dict(k=k, psi=np.degrees(psi), wz=X[k, w + 2], ca=ca, cb=cb, qL=qL, qR=qR, sL=sL, sR=sR, gaps=[f[0] for f in fs], feats=[f[1] for f in fs],
                            nrm=[Rc @ f[2] for f in fs], fn=cf, dz=pc[2] - t.x_0[a + 2], dxy=np.linalg.norm(pc[:2] - t.x_0[a:a + 2]), ja=ja))
        return out
    def summ(o):
        # stage where the larger of the two jaws' smallest gaps is smallest
        g = np.array([[min(s['gaps'][0:2]), min(s['gaps'][2:4])] for s in o])
        ks = int(np.argmin(g.max(1))); s = o[ks]
        iL = int(np.argmin(s['gaps'][0:2])); iR = 2 + int(np.argmin(s['gaps'][2:4]))
        opp = -float(s['nrm'][iL] @ s['nrm'][iR])
        strad = (s['sL'] > 0) and (s['sR'] > 0) and abs(s['cb']) < (0.025 + PR)
        return dict(ks=ks, gL=1e3 * g[ks, 0], gR=1e3 * g[ks, 1], fL=s['feats'][iL], fR=s['feats'][iR], opp=opp, psi=s['psi'], wz=1e3 * s['wz'],
                    qL=1e3 * s['qL'], qR=1e3 * s['qR'], sL=1e3 * s['sL'], sR=1e3 * s['sR'], ca=1e3 * s['ca'], cb=1e3 * s['cb'], kin_strad=bool(strad),
                    feats=''.join(f'{f:>5s}' for f in s['feats']), fn=s['fn'].round(3).tolist(), dz=1e3 * max(x['dz'] for x in o), dxy=1e3 * o[-1]['dxy'])
    last = first[-1]
    tr = np.asarray(last['tr']) if 'tr' in last else None
    S = [(int(r['it']), summ(look(np.asarray(r['X']), np.asarray(r['W'])))) for r in first]
    ever = next((it for it, s in S if s['opp'] >= 0.3 and max(s['gL'], s['gR']) < 6), None)
    psi0 = S[0][1]['psi']; dpsi = max(abs(s['psi'] - psi0) for it, s in S)
    s = S[-1][1]
    row = dict(seed=seed, n=S[-1][0], status=int(last.get('status', -1)), r=float(last['r']), ever=ever, psi0=psi0, dpsi=dpsi, strad_end=bool(s['opp'] >= 0.3 and max(s['gL'], s['gR']) < 6), collapsed=bool(max(s['qL'], s['qR']) < 10), **s)
    if tr is not None:
        row.update(dw_med=float(np.median(tr[:, 7])), d_med=float(np.median(tr[:, 6])), infpr_end=float(tr[-1, 3]), infdu_end=float(tr[-1, 4]), mu_end=float(tr[-1, 5]))
    rows.append(row)
    print(f"s{seed:2d} n {row['n']:3d} st {row['status']} r {row['r']:.3f} | ks {s['ks']:2d} gap {s['gL']:5.1f} {s['gR']:5.1f} feat {s['fL']:>3s} {s['fR']:>3s} [{s['feats']}] opp {s['opp']:5.2f} | psi {s['psi']:6.1f} wz {s['wz']:5.1f} "
          f"q {s['qL']:4.1f} {s['qR']:4.1f} slack {s['sL']:6.1f} {s['sR']:6.1f} ca {s['ca']:6.1f} cb {s['cb']:6.1f} kinS {int(s['kin_strad'])} ever {ever} | cube dz {s['dz']:5.1f} dxy {s['dxy']:5.1f}"
          + (f" | dw {row['dw_med']:.0f} |d| {row['d_med']:.4f} infpr {row['infpr_end']:.1e} infdu {row['infdu_end']:.1e} lmu {row['mu_end']:.1f}" if tr is not None else ''), flush=True)
    if prof_seed == seed:
        for it, s in S:
            i = np.searchsorted(tr[:, 0], it) - 1 if tr is not None else None
            trs = f" | obj {tr[i, 2]:.3f} infpr {tr[i, 3]:.1e} infdu {tr[i, 4]:.1e} lmu {tr[i, 5]:.1f} |d| {tr[i, 6]:.4f} dw {tr[i, 7]:.0f} a {tr[i, 9]:.2f}" if tr is not None and i >= 0 else ''
            print(f"   it {it:3d} ks {s['ks']:2d} gap {s['gL']:5.1f} {s['gR']:5.1f} [{s['feats']}] opp {s['opp']:5.2f} psi {s['psi']:5.1f} wz {s['wz']:5.1f} q {s['qL']:4.1f} {s['qR']:4.1f} slack {s['sL']:6.1f} {s['sR']:6.1f} "
                  f"ca {s['ca']:6.1f} cb {s['cb']:6.1f} kinS {int(s['kin_strad'])} fn {s['fn']} dz {s['dz']:4.1f}" + trs)
n = len(rows)
if n:
    big = [r for r in rows if abs(r['psi0']) >= 17]; small = [r for r in rows if abs(r['psi0']) < 17]
    print(f"== {lab} {name}: n {n} | straddle (true normals, opp >= 0.3, gaps < 6 mm) ever {sum(r['ever'] is not None for r in rows)} at end {sum(r['strad_end'] for r in rows)}"
          f" | by |psi0|: >= 17 deg {sum(r['ever'] is not None for r in big)}/{len(big)}, < 17 deg {sum(r['ever'] is not None for r in small)}/{len(small)}"
          f" | jaws collapsed (< 10 mm both) {sum(r['collapsed'] for r in rows)} | IP status != 0: {sum(r['status'] != 0 for r in rows)} | median its {np.median([r['n'] for r in rows]):.0f}"
          f" | max wrist-yaw change (deg) median {np.median([r['dpsi'] for r in rows]):.2f} max {max(r['dpsi'] for r in rows):.2f}")
json.dump(rows, open(os.path.join(os.environ.get('GEO_OUT', '.'), f'geo_{lab}.json'), 'w'), default=float)
