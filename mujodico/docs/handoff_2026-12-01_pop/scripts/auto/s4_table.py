"""S4: per-task table of a label's bench.jsonl summaries (+ best accepted plan stats). usage: s4_table.py LABEL"""
import json, sys, collections
lab = sys.argv[1]; R = collections.defaultdict(list); S = {}
for l in open('mujodico/docs/handoff_2026-12-01_pop/results/auto/bench.jsonl'):
    try: r = json.loads(l)
    except Exception: continue
    if r.get('label') != lab: continue
    if r.get('summary'): S[(r['task'], r['seed'])] = r
    else: R[(r['task'], r['seed'])].append(r)
for (t, s), r in sorted(S.items()):
    rows = R[(t, s)]; acc = [x for x in rows if x.get('nlp_ok')]
    pm = min([x.get('plan_metric', 9) for x in acc], default=None)
    print(f"{t:24s} s{s}: final {r['final'] if r['final'] is None else round(r['final'], 4)}  ok {r['ok']} robust {r['robust']}  plans {len(acc)}/{len(rows)} accepted, "
          f"best plan metric {pm if pm is None else round(pm, 5)}, nlp s {[x.get('nlp_s') for x in rows]}, wall {r['wall']} s, static rej {r['n_static_rejected']}")
