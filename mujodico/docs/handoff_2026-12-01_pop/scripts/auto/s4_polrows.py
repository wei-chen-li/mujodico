"""S4: append check_fine 'FINE {...}' lines from stdin to results/auto/bench.jsonl as polish rows. usage: ... | s4_polrows.py LABEL"""
import sys, json
lab = sys.argv[1]; out = open('mujodico/docs/handoff_2026-12-01_pop/results/auto/bench.jsonl', 'a')
for l in sys.stdin:
    if not l.startswith('FINE '): continue
    r = json.loads(l[5:]); r.update(label=lab, polish=True, summary=True, ok=r['solved']); out.write(json.dumps(r) + '\n'); print(r)
