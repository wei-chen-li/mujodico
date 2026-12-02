"""HP8 tables. (A) gate rerun vs stored GN2 / GN2LJ rows; (B) R2P on PushT2d / PushBox2d (base-law judge, true goal < 0.01).
  python hp8_score.py gate HP8G
  python hp8_score.py r2p T PushT2d 20 0:18
"""
import json, sys, os, collections
import numpy as np
P = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..')
R = os.path.join(P, 'results', 'hp8')
GATEO = os.path.join(P, '..', 'handoff_2026-11-22', 'results', 'vcycle', 'gateO.jsonl')


def med(v): v = [x for x in v if x is not None and np.isfinite(x)]; return float(np.median(v)) if v else float('nan')


def load(fn, labels):
    d = collections.defaultdict(dict)
    if not os.path.exists(fn): return d
    for l in open(fn):
        try: r = json.loads(l)
        except Exception: continue
        lab = r.get('label')
        if lab in labels: d[(r['task'], lab[len(labels[0]):] if lab != labels[0] else '')][r['seed']] = r
    return d


def gate(L):
    cur = load(os.path.join(R, 'gate', 'gate.jsonl'), [L, L + 'p1', L + 'p2'])
    st = {b: load(GATEO, [b, b + 'p1', b + 'p2']) for b in ('GN2', 'GN2LJ')}
    keys = sorted(set(st['GN2']) | set(cur))
    tot = collections.Counter()
    print(f'{"task":36s} {"n":>3s} {"GN2 ok":>6s} {"GN2 t":>7s} {"GN2LJ ok":>8s} {"rerun ok":>8s} {"rerun t":>8s}  changed seeds')
    for k in keys:
        a = st['GN2'].get(k, {}); j = st['GN2LJ'].get(k, {}); c = cur.get(k, {})
        ok = lambda d: sum(r['true_ok'] for r in d.values()); tm = lambda d: sum(r['time'] for r in d.values())
        ch = [s for s in c if s in a and a[s]['true_ok'] != c[s]['true_ok']]
        name = k[0] + (f' ({k[1]})' if k[1] else '')
        print(f'{name:36s} {len(a):3d} {ok(a):6d} {tm(a):7.0f} {ok(j):8d} {ok(c):5d}/{len(c):<2d} {tm(c):8.0f}  {ch}')
        tot['n'] += len(a); tot['a'] += ok(a); tot['j'] += ok(j); tot['c'] += ok(c); tot['nc'] += len(c); tot['ta'] += tm(a); tot['tc'] += tm(c)
        tot['ta_c'] += sum(a[s]['time'] for s in c if s in a)
    print(f'{"TOTAL":36s} {tot["n"]:3d} {tot["a"]:6d} {tot["ta"]:7.0f} {tot["j"]:8d} {tot["c"]:5d}/{tot["nc"]:<2d} {tot["tc"]:8.0f}'
          f'  (stored time on the rerun seeds {tot["ta_c"]:.0f}s)')


def rows(fn):
    fn = os.path.join(R, 'polish', fn)
    if not os.path.exists(fn): return {}
    out = {}
    for l in open(fn):
        try: r = json.loads(l); out[r['seed']] = r
        except Exception: pass
    return out


def line(name, Rw, pre=None):
    if not Rw: print(f'{name:12s} (no rows)'); return
    ok = [s for s in Rw if Rw[s]['true_ok']]; t = {s: Rw[s]['time'] for s in Rw}
    tt = {s: t[s] + (pre.get(s, 0.) if pre else 0.) for s in Rw}
    print(f'{name:12s} solved {len(ok):2d}/{len(Rw)}  med goal {med([Rw[s]["true_goal"] for s in Rw]):.4f}  '
          f'med polish {med(list(t.values())):6.1f}s (mean {np.mean(list(t.values())):5.1f}, max {max(t.values()):5.1f})  '
          f'med total {med(list(tt.values())):6.1f}s  misses {sorted(set(Rw) - set(ok))}')


def r2p(tag, task, N, seeds):
    s0, s1 = (int(v) for v in seeds.split(':')); S = range(s0, s1)
    root = {}; head = None; rf = os.path.join(R, f'root_{tag}', 'root_mpc.jsonl')
    if os.path.exists(rf):
        for l in open(rf): r = json.loads(l); root[r['seed']] = r; head = r
    rnd = {}
    for s in S:
        f = os.path.join(R, f'rnd_{tag}', f'N{N}_s{s}.json')
        if os.path.exists(f): rnd[s] = json.load(open(f))
    xf = {}; f = os.path.join(R, f'xfer_{tag}', 'xfer.jsonl')
    if os.path.exists(f):
        for l in open(f): r = json.loads(l); xf[r['seed']] = r
    pre = {s: root.get(s, {}).get('solve_s', 0.) + rnd.get(s, {}).get('total_s', 0.) + xf.get(s, {}).get('xfer_s', 0.) for s in S}
    print(f'=== {task} ({tag}) seeds {seeds}: build once {head.get("build_total_s", float("nan")) if head else float("nan"):.0f}s; '
          f'root solve med {med([r["solve_s"] for r in root.values()]):.1f}s; round med {med([r.get("total_s") for r in rnd.values()]):.1f}s; '
          f'xfer med {med([r.get("xfer_s") for r in xf.values()]):.2f}s')
    gaps = [(rnd[s]['best_cost'] - root[s]['lb']) / root[s]['lb'] for s in rnd if 'best_cost' in rnd[s] and s in root and root[s].get('lb')]
    print(f'  plans: {sum("best_cost" in r for r in rnd.values())}/{len(S)} seeds with a feasible MFX plan; base cands feasible med '
          f'{med([r.get("base_feasible") for r in rnd.values()])}/{med([r.get("n_base") for r in rnd.values()])}; gap to lb med {med(gaps):.2f}; '
          f'no plan: {[s for s in S if "best_cost" not in rnd.get(s, {})]}')
    p0 = {s: r['p0_goal_openloop'] for s, r in xf.items() if 'p0_goal_openloop' in r}
    print(f'  P0 (xfer rollout, f64): solved {sum(v < 0.01 for v in p0.values())}/{len(S)}, med goal {med(list(p0.values())):.4f}, '
          f'track rms med {med([r["best"]["track_rms"] for r in xf.values() if "best" in r]) * 1000:.1f} mm, end yaw err med '
          f'{med([r["best"]["end_yaw_err"] for r in xf.values() if "best" in r]):.3f} rad, end pos err med '
          f'{med([r["best"]["end_pos_err"] for r in xf.values() if "best" in r]) * 100:.1f} cm')
    line('V14 base', rows(f'{tag}_V14.jsonl'))
    for arm in ('P1', 'P2'):
        Rw = rows(f'{tag}_{arm}.jsonl'); line(arm, Rw, pre)
        ev = [r for r in Rw.values() for e in r.get('events', []) if e and e[0] == 'from-us']
    B = rows(f'{tag}_V14.jsonl'); P2 = rows(f'{tag}_P2.jsonl')
    com = [s for s in B if s in P2]
    if com:
        print(f'  P2 vs V14 per seed: polish faster on {sum(P2[s]["time"] < B[s]["time"] for s in com)}/{len(com)}, '
              f'lower goal on {sum(P2[s]["true_goal"] < B[s]["true_goal"] for s in com)}/{len(com)}')


if __name__ == '__main__':
    if sys.argv[1] == 'gate': gate(sys.argv[2])
    else: r2p(sys.argv[2], sys.argv[3], int(sys.argv[4]), sys.argv[5])
