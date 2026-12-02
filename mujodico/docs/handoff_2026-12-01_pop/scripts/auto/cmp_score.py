"""table for cmp_stages arms: per seed best final (solved < 0.01), IK-feasible / rejected counts, opposing-pinch share."""
import os, sys, json, re, glob
D = 'mujodico/docs/handoff_2026-12-01_pop'
for arm in ['ORACLE', 'BASE_S', 'F1_S', 'ORACLE_S', 'BASE_NP_S', 'ORACLE_NP_S']:
    cells = []; nsol = 0; nrob = 0
    for s in range(40, 48):
        f = f'{D}/logs/auto/cmp/{arm}_{s}.log'
        if not os.path.exists(f): cells.append('  -  '); continue
        t = open(f).read(); fin = [json.loads(l) for l in t.splitlines() if l.startswith('{')]
        m = re.search(r'IK feasibility: (\d+) feasible, (\d+) rejected', t)
        if not m: cells.append(' run '); continue
        b = min((r['final'] for r in fin), default=None)
        rob = any(r['ok'] and r.get('final_fine', 9) < 0.01 for r in fin)
        nsol += b is not None and b < 0.01; nrob += rob
        cells.append(f"{b:.3f}{'R' if rob else ''}({m.group(1)}/{int(m.group(1))+int(m.group(2))})" if b is not None else f"none(0/{m.group(2)})")
    print(f'{arm:9s} solved {nsol}/8 robust {nrob}  ' + '  '.join(cells))
