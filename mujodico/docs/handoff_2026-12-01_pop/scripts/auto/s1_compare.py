"""S1: gate table, S1 rows vs stored IPOPT-only rows (results/auto/bench.jsonl).
  python s1_compare.py S1LABEL BASELABEL TASK SEEDS(a-b)"""
import sys, json, os
lab, base, task, sd = sys.argv[1:5]; a, b = map(int, sd.split('-')); seeds = range(a, b + 1)
R = [json.loads(l) for l in open(os.path.join(os.path.dirname(__file__), '../../results/auto/bench.jsonl'))]
def nlp_base(rows):   # NLP wall of the IPOPT-only pipeline: round-0 rows carry all rounds' solve time (transfers come after)
    return sum(r['nlp_s'] for r in rows if not r.get('summary') and not r.get('round'))
tot = dict(bs=0, br=0, ss=0, sr=0, bt=0.0, st=0.0, n=0)
print(f'{"seed":>4} | {"IPOPT-only final":>16} ok rob  nlp_s acc | {"S1 final":>10} ok rob abstract_s (alpas+ipopt) acc | speedup')
for s in seeds:
    B = [r for r in R if r['label'] == base and r['task'] == task and r['seed'] == s]; S = [r for r in R if r['label'] == lab and r['task'] == task and r['seed'] == s]
    bs = [r for r in B if r.get('summary')]; ss = [r for r in S if r.get('summary')]
    if not bs or not ss: print(s, 'missing', len(bs), len(ss)); continue
    bs, ss = bs[-1], ss[-1]; tb = nlp_base(B); t_s = ss['abstract_s']
    nb = sum(1 for r in B if r.get('nlp_ok') and not r.get('summary')); ns = sum(1 for r in S if r.get('nlp_ok') and not r.get('summary'))
    f = lambda v: 'None' if v is None else f'{v:.4f}'
    print(f'{s:4d} | {f(bs["final"]):>16} {int(bs["ok"])}  {int(bs["robust"])}  {tb:6.0f} {nb:3d} | {f(ss["final"]):>10} {int(ss["ok"])}  {int(ss["robust"])}  {t_s:6.0f} ({ss["alpas_s"]:.0f}+{ss["ipopt_s"]:.0f}) {ns:3d} | {tb / max(t_s, 1e-9):.1f}x')
    tot['bs'] += bs['ok']; tot['br'] += bs['robust']; tot['ss'] += ss['ok']; tot['sr'] += ss['robust']; tot['bt'] += tb; tot['st'] += t_s; tot['n'] += 1
print(f'total ({tot["n"]} seeds): IPOPT-only solved {tot["bs"]} robust {tot["br"]} NLP {tot["bt"]:.0f}s | S1 solved {tot["ss"]} robust {tot["sr"]} abstract {tot["st"]:.0f}s | {tot["bt"] / max(tot["st"], 1e-9):.2f}x')
