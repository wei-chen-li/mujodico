"""S9 gate table from results/auto/bench.jsonl: per (label, task): seeds, static rejects / tried, NLP accepted / solves,
NLP iteration-cap hits, solved / robust, median + total wall.   python s9_table.py LABEL..."""
import json, sys, collections, numpy as np
rows = [json.loads(l) for l in open('mujodico/docs/handoff_2026-12-01_pop/results/auto/bench.jsonl') if l.strip()]
labs = sys.argv[1:]; agg = collections.OrderedDict()
for r in rows:
    if r.get('label') not in labs: continue
    k = (r['task'], r['label']); a = agg.setdefault(k, dict(seeds={}, nlp=0, ok=0, cap=0, it=[]))
    if r.get('summary'): a['seeds'][r['seed']] = r; continue
    if 'nlp' in r: a['nlp'] += 1; a['ok'] += bool(r.get('nlp_ok')); a['cap'] += r['nlp'] == 'Maximum_Iterations_Exceeded'; a['it'].append(r['nlp_iters'])
print('static: candidates passing the exact static grasp check / checked (sampler: checked in rank order until --try pass; rounding: all roundings checked up front)')
print(f"{'task':28s} {'label':14s} seeds static_pass/checked  nlp_ok/nlp  maxit  solved robust  wall_med  wall_sum  finals")
for (t, l), a in sorted(agg.items()):
    S = a['seeds'].values(); n = len(S)
    rej = sum(s['n_static_rejected'] for s in S); tri = sum(s['n_tried'] for s in S)
    chk = sum(s.get('n_cand', s['n_tried'] + s['n_static_rejected']) if 'n_cand' in s else s['n_tried'] + s['n_static_rejected'] for s in S)   # candidates static-checked
    w = [s['wall'] for s in S]; fin = {s['seed']: (round(s['final'], 4) if s['final'] is not None else None) for s in S}
    print(f"{t:28s} {l:14s} {n:5d} {chk - rej:5d}/{chk:<5d}      {a['ok']:3d}/{a['nlp']:<4d}  {a['cap']:5d}  {sum(s['ok'] for s in S):5d} {sum(s['robust'] for s in S):5d}  "
          f"{np.median(w) if w else 0:8.0f}  {sum(w):8.0f}  {dict(sorted(fin.items()))}")
