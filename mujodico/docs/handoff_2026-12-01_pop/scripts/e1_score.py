"""E1 table: per arm solved / 30 (base-law judge: lfddp_v true goal < 0.01), median true goal, time split.
  python e1_score.py v1:root:rnd:xfer_v1 v2:root2:rnd2m:xfer_v2
"""
import json, sys, os
import numpy as np
E = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'results', 'e1')


def rows(fn):
    fn = os.path.join(E, 'polish', fn)
    if not os.path.exists(fn): return {}
    out = {}
    for l in open(fn):
        r = json.loads(l); out[r['seed']] = r
    return out


def med(v): v = [x for x in v if x is not None and np.isfinite(x)]; return float(np.median(v)) if v else float('nan')


def line(name, R, pre=None):
    if not R: print(f'{name:14s} (no rows)'); return
    ok = [s for s in R if R[s]['true_ok']]; t = {s: R[s]['time'] for s in R}
    tt = {s: t[s] + (pre.get(s, 0.) if pre else 0.) for s in R}
    print(f'{name:14s} solved {len(ok):2d}/{len(R)}  med goal {med([R[s]["true_goal"] for s in R]):.4f}  '
          f'med polish t {med(list(t.values())):6.1f}s  med total t {med(list(tt.values())):6.1f}s  '
          f'med total t (solved) {med([tt[s] for s in ok]):6.1f}s  mean total {np.mean(list(tt.values())):6.1f}s  '
          f'misses {sorted(set(R) - set(ok))}')


def main():
    base = rows('V14b' and 'base.jsonl')
    for b in ('base.jsonl', 'clean_V14.jsonl'):
        line(b.replace('.jsonl', ''), rows(b))
    for spec in sys.argv[1:]:
        tag, rd, nd, xd = spec.split(':')
        root = {}; head = None
        rf = os.path.join(E, rd, 'root_mpc.jsonl')
        if os.path.exists(rf):
            for l in open(rf): r = json.loads(l); root[r['seed']] = r; head = r
        rnd = {}
        for s in range(30):
            f = os.path.join(E, nd, f'N28_s{s}.json')
            if os.path.exists(f):
                r = json.load(open(f)); rnd[s] = r
        xf = {}
        f = os.path.join(E, xd, 'xfer.jsonl')
        if os.path.exists(f):
            for l in open(f): r = json.loads(l); xf[r['seed']] = r
        pre = {s: root.get(s, {}).get('solve_s', 0.) + rnd.get(s, {}).get('total_s', 0.) + xf.get(s, {}).get('xfer_s', 0.) for s in range(30)}
        print(f'--- {tag}: build (once) {head.get("build_total_s", float("nan")) if head else float("nan"):.0f}s; '
              f'root solve med {med([r["solve_s"] for r in root.values()]):.1f}s; round med {med([r.get("total_s") for r in rnd.values()]):.1f}s; '
              f'xfer med {med([r.get("xfer_s") for r in xf.values()]):.1f}s (first seed incl. jit)')
        gaps = [(rnd[s]['best_cost'] - root[s]['lb']) / root[s]['lb'] for s in rnd if 'best_cost' in rnd[s] and s in root and root[s].get('lb')]
        print(f'    plans: {sum("best_cost" in r for r in rnd.values())}/30 seeds with a feasible MFX plan; '
              f'base candidates feasible med {med([r.get("base_feasible") for r in rnd.values()])}/{med([r.get("n_base") for r in rnd.values()])}; '
              f'gap to lb med {med(gaps):.2f}')
        p0 = {s: r['p0_goal_openloop'] for s, r in xf.items() if 'p0_goal_openloop' in r}
        print(f'    P0: solved {sum(v < 0.01 for v in p0.values())}/30, med goal {med(list(p0.values())):.4f}, '
              f'track rms med {med([r["best"]["track_rms"] for r in xf.values() if "best" in r]) * 1000:.1f} mm, '
              f'end yaw err med {med([r["best"]["end_yaw_err"] for r in xf.values() if "best" in r]):.3f} rad, '
              f'end pos err med {med([r["best"]["end_pos_err"] for r in xf.values() if "best" in r]) * 100:.1f} cm')
        for arm in ('P1', 'P2'):
            line(f'{tag}_{arm}', rows(f'{tag}_{arm}.jsonl'), pre)


if __name__ == '__main__': main()
