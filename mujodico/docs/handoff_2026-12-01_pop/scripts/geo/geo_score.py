"""E1 / E3 / E9 tables from result rows.
  python geo_score.py e1 TAG1 TAG2 ...      rounding (results/geo/rnd_<TAG>_s*.json) + P0 (results/geo/p0.jsonl, label TAG)
"""
import os, sys, json, glob, statistics as st
R = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), 'results', 'geo')


def rnd_stats(tag):
    J = []
    for f in glob.glob(f'{R}/rnd_{tag}_s*.json'):
        try: J.append(json.load(open(f)))
        except Exception: pass
    if not J: return None
    lh = sum(1 for j in J if 'LIFT-HELD' in (j.get('top_cls') or []))
    nb = sum(j['n_base'] for j in J); fb = sum(j['base_feasible'] for j in J)
    return dict(n=len(J), lift_held=lh, feas=fb / max(nb, 1), cands=nb / len(J), t_med=st.median(j['total_s'] for j in J),
                best_med=st.median(j['best_cost'] for j in J if j.get('best_cost') is not None) if any(j.get('best_cost') for j in J) else None,
                distinct_top=st.median(len(set(round(c, 4) for c in j.get('top_costs', []))) for j in J))


def p0_stats(tag, path=None):
    f = path or f"{R}/p0.jsonl"
    if not os.path.exists(f): return None
    rows = [json.loads(l) for l in open(f)]
    pl = [r for r in rows if r['label'] == tag]; fj = [r for r in rows if r['label'] == tag + '_dt/2']
    if not pl: return None
    seeds = sorted({r['seed'] for r in pl}); ok = sorted({r['seed'] for r in pl if r['ok']}); rob = sorted({r['seed'] for r in fj if r.get('robust')})
    return dict(seeds=len(seeds), solved=len(ok), robust=len(rob), plans_ok=sum(r['ok'] for r in pl), plans=len(pl), ok_seeds=ok)


def lp_time(tag):
    f = f'{R}/{tag}.jsonl'
    if not os.path.exists(f): return None
    L = [json.loads(l) for l in open(f)]
    return st.median(r.get('wall', r.get('solve_wall', 0)) for r in L)


def e1(tags):
    print('| arm | rounded seeds | LIFT-HELD seeds | Markov feasible | distinct top costs (med) | round s/seed (med) | P0 solved | robust dt/2 | plans solving |')
    print('|---|---|---|---|---|---|---|---|---|')
    for t in tags:
        r = rnd_stats(t); p = p0_stats(t)
        if r is None: print(f'| {t} | - |'); continue
        ps = f"{p['solved']}/{p['seeds']} | {p['robust']} | {p['plans_ok']}/{p['plans']}" if p else '- | - | -'
        print(f"| {t} | {r['n']} | {r['lift_held']} | {100 * r['feas']:.0f}% of {r['cands']:.0f} | {r['distinct_top']:.0f} | {r['t_med']:.0f} | {ps} |")


def roots(files):
    """summary of pop_mroot-style jsonl files (+ PEAK / setup lines of the matching logs)"""
    print('| root | seeds | setup s | solve s/seed (med) | its (med) | lb (med) | status | peak GPU GB |'); print('|---|---|---|---|---|---|---|---|')
    for f in files:
        L = [json.loads(l) for l in open(f)] if os.path.exists(f) else []
        log = os.path.join(os.path.dirname(R), '..', 'logs', 'geo', os.path.basename(f).replace('.jsonl', '.log')); peak = '-'
        if os.path.exists(log):
            for l in open(log):
                if l.startswith('PEAK {'): peak = f"{json.loads(l[5:])['peak_gb']:.1f}"
        if not L: print(f'| {os.path.basename(f)} | 0 |'); continue
        print(f"| {os.path.basename(f)[:-6]} | {len(L)} | {L[0]['setup_s']:.0f} | {st.median(r['solve_wall'] for r in L):.1f} | "
              f"{st.median(r['its'] for r in L):.0f} | {st.median(r['lb'] for r in L if r['lb'] is not None):.2f} | {sorted(set(r['status'] for r in L))} | {peak} |")


if __name__ == '__main__':
    if sys.argv[1] == 'roots': roots(sys.argv[2:]); sys.exit()
    if sys.argv[1] == 'e1': e1(sys.argv[2:])
