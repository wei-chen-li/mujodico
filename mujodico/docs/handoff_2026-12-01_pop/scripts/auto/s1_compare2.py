"""S1: hybrid vs ipopt rows of the merged pipeline (both write abstract_s).  python s1_compare2.py HLABEL ILABEL TASK a-b"""
import sys, json, os
H, I, task, sd = sys.argv[1:5]; a, b = map(int, sd.split('-'))
R = [json.loads(l) for l in open(os.path.join(os.path.dirname(__file__), '../../results/auto/bench.jsonl'))]
get = lambda lab, s: ([r for r in R if r['label'] == lab and r['task'] == task and r['seed'] == s and r.get('summary')] or [None])[-1]
f = lambda v: 'None' if v is None else f'{v:.4f}'
T = dict(hs=0, hr=0, is_=0, ir=0, ha=0, hp=0, ia=0, hw=0, iw=0, n=0)
print(f'{task}\nseed | ipopt final ok rob abstract wall | hybrid final ok rob abstract (+prewarm) wall | abstract speedup')
for s in range(a, b + 1):
    h, i = get(H, s), get(I, s)
    if not h or not i: print(f'{s:4d} missing hybrid={bool(h)} ipopt={bool(i)}'); continue
    print(f'{s:4d} | {f(i["final"]):>8} {int(i["ok"])} {int(i["robust"])} {i["abstract_s"]:7.0f} {i["wall"]:6.0f} | {f(h["final"]):>8} {int(h["ok"])} {int(h["robust"])} {h["abstract_s"]:7.0f} (+{h.get("alpas_prewarm_s", 0):.0f}) {h["wall"]:6.0f} | {i["abstract_s"] / max(h["abstract_s"], 1e-9):.1f}x')
    T['hs'] += h['ok']; T['hr'] += h['robust']; T['is_'] += i['ok']; T['ir'] += i['robust']; T['ha'] += h['abstract_s']; T['hp'] += h.get('alpas_prewarm_s', 0); T['ia'] += i['abstract_s']; T['hw'] += h['wall']; T['iw'] += i['wall']; T['n'] += 1
print(f'total {T["n"]}: ipopt {T["is_"]} solved {T["ir"]} robust, abstract {T["ia"]:.0f}s wall {T["iw"]:.0f}s | hybrid {T["hs"]} solved {T["hr"]} robust, abstract {T["ha"]:.0f}s (+prewarm {T["hp"]:.0f}s) wall {T["hw"]:.0f}s | {T["ia"] / max(T["ha"], 1e-9):.2f}x ({T["ia"] / max(T["ha"] + T["hp"], 1e-9):.2f}x incl. prewarm)')
