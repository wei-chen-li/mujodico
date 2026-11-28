"""Section-15 full-solver table: per arm, solved / n on seeds 0-19 and 20-39, with the old arms NS / NSW15 (cube) or PAf (capsule)
counted on the SAME seeds.  usage (from this folder): python3 scripts/an_rows15.py"""
import json, glob, collections, statistics as st
def rows(pattern, labels=None):
    out = collections.defaultdict(dict)
    for f in glob.glob(pattern):
        for l in open(f, errors='ignore'):
            if not l.startswith('{'): continue
            try: r = json.loads(l)
            except Exception: continue
            if 'true_ok' in r and (labels is None or r.get('label') in labels):
                out[(r['label'], r['task'])][r['seed']] = (int(r['true_ok']), r['true_goal'], r['it'] + r['ip_its'], r['time'])
    return out
new = rows('results/rg/logs/log_*.txt')
old = collections.defaultdict(dict)
for pat in ('results/*/*.jsonl', 'results/*/logs/*.txt'):
    for k, v in rows(pat, ('NS', 'NSW15', 'PAf')).items():
        if 'rg' not in pat: old[k].update(v)
old = {k: v for k, v in old.items()}
def cnt(d, seeds): return sum(d[s][0] for s in seeds if s in d), sum(1 for s in seeds if s in d)
print('| Label | Task | s0-19 solved | old best on the same seeds | s20-39 solved | old on the same seeds | lifted (r < 0.3), all seeds | median its (solved) | solved seeds 0-19 |')
print('|---|---|---|---|---|---|---|---|---|')
for (lab, task), d in sorted(new.items()):
    if lab in ('ABr',): continue
    a = [s for s in d if s < 20]; b = [s for s in d if 20 <= s < 40]
    refs = [('NS', 'GripperCubeLift'), ('NSW15', 'GripperCubeLift')] if task == 'GripperCubeLift' else ([('PAf', 'GripperCapsuleLift')] if task == 'GripperCapsuleLift' else [])
    def ref(seeds):
        if not seeds or not refs: return '-'
        return ', '.join(f'{r[0]} {cnt(old.get(r, {}), seeds)[0]}/{cnt(old.get(r, {}), seeds)[1]}' for r in refs)
    sol = [d[s][2] for s in d if d[s][0]]
    print(f"| {lab} | {task} | {cnt(d, a)[0]}/{len(a)} | {ref(a)} | {str(cnt(d, b)[0]) + '/' + str(len(b)) if b else '-'} | {ref(b)} | {sum(1 for s in d if d[s][1] < 0.3)}/{len(d)} | {int(st.median(sol)) if sol else '-'} | {sorted(s for s in a if d[s][0])} |")
