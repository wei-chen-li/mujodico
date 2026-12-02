"""Merge the shard rows of auto_e2e.py --shard i/n for one (label, task, seed) with the sequential semantics:
candidates in rank order; candidate r is used iff r < ntry and fewer than `top` round-0 accepted plans came from ranks < r.
usage: merge_shards.py LABEL TASK SEED [--try 4] [--top 2]"""
import os, sys, json, shutil, argparse
HERE = os.path.dirname(os.path.abspath(__file__)); RES = os.path.join(HERE, '..', '..', 'results', 'auto')
ap = argparse.ArgumentParser(); ap.add_argument('label'); ap.add_argument('task'); ap.add_argument('seed', type=int)
ap.add_argument('--try', dest='ntry', type=int, default=4); ap.add_argument('--top', type=int, default=2); a = ap.parse_args()
rows, shs = [], []
for l in open(os.path.join(RES, 'bench.jsonl')):
    r = json.loads(l)
    if r.get('label') != a.label or r.get('task') != a.task or r.get('seed') != a.seed: continue
    if r.get('shard_summary'): shs.append(r)
    elif 'cand_rank' in r: rows.append(r)
rows.sort(key=lambda r: (r['cand_rank'], r.get('jitter', 0), r.get('round', 0)))
used, best = [], None
for rk in sorted({r['cand_rank'] for r in rows}):
    if rk >= a.ntry or sum(1 for r in used if r.get('nlp_ok') and not r.get('round')) >= a.top: break
    for r in rows:
        if r['cand_rank'] != rk: continue
        used.append(r)
        if 'key' in r and (best is None or r['key'] < best['key']): best = r
summ = dict(label=a.label, task=a.task, seed=a.seed, summary=True, merged_shards=len(shs), lp_s=max((s['lp_s'] for s in shs), default=0),
            wall=max((s['wall'] for s in shs), default=0), cpu_s=sum(s['wall'] for s in shs), n_tried=len({r['cand_rank'] for r in used}),
            n_static_rejected=max((s['n_static_rejected'] for s in shs), default=0), n_nlp_ok=sum(1 for r in used if r.get('nlp_ok')),
            final=best['final'] if best else None, ok=bool(best and best['ok']), robust=bool(best and best['ok'] and best.get('final_fine', 9) < 0.01))
if best:
    src = os.path.join(RES, 'shards', f"{a.label}_{a.task}_{a.seed}_r{best['cand_rank']}_j{best['jitter']}_d{best.get('round', 0)}.npz")
    shutil.copy(src, os.path.join(RES, f'{a.label}_{a.task}_{a.seed}.npz'))
with open(os.path.join(RES, 'bench.jsonl'), 'a') as fh: fh.write(json.dumps(summ) + '\n')
print('MERGED', json.dumps(summ))
