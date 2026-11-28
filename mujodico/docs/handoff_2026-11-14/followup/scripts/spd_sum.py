"""Summarize speed-eval rows vs R5: success, precision, time per task and label."""
import json, sys, collections, numpy as np
SP='/tmp/claude-1000/-home-gchou-PycharmProjects-mujodico-main-dev-mujodico/9ca7e4b3-49a1-4858-9257-9f68499176c4/scratchpad'
f = sys.argv[1] if len(sys.argv) > 1 else f'{SP}/runs/SPD/eval.jsonl'
rows = [json.loads(l) for l in open(f)]
R5 = {(r['task'], r['seed']): r for r in map(json.loads, open(f'{SP}/runs/R5/V3HB.jsonl'))}
G = collections.defaultdict(list)
for r in rows: G[(r['label'], r['task'])].append(r)
for (lab, t), rs in sorted(G.items()):
  ok = [r for r in rs if r['true_ok']]
  base = [R5[(t, r['seed'])] for r in rs if (t, r['seed']) in R5]
  print(f"{lab:14s} {t[:22]:22s} ok {len(ok)}/{len(rs)} (R5 {sum(b['true_ok'] for b in base)}/{len(base)})"
        f" med goal(ok) {np.median([r['true_goal'] for r in ok]) if ok else float('nan'):.4f}"
        f" (R5 {np.median([b['true_goal'] for b in base if b['true_ok']]) if base else float('nan'):.4f})"
        f" time med {np.median([r['time'] for r in rs]):.0f}s sum {sum(r['time'] for r in rs):.0f}s"
        f" fails {[r['seed'] for r in rs if not r['true_ok']]}")
