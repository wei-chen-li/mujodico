"""E3: compare excursion ends (reason, it, acc) and final goal of two T row sets, seed by seed.
usage: e3_compare.py <a.jsonl> <labelA> <b.jsonl> <labelB>"""
import sys, json
fa, la, fb, lb = sys.argv[1:5]
A = {r['seed']: r for r in map(json.loads, open(fa)) if r['label'] == la}
B = {r['seed']: r for r in map(json.loads, open(fb)) if r['label'] == lb}
same = 0
for s in sorted(set(A) & set(B)):
  ea = [(h['reason'], h['it'], h['acc']) for h in A[s]['hist']]
  eb = [(h['reason'], h['it'], h['acc']) for h in B[s]['hist']]
  ok = ea == eb
  same += ok
  print(f"seed {s:2d} {'SAME' if ok else 'DIFF'}  goal {A[s]['true_goal']:.5f} {B[s]['true_goal']:.5f}  it {A[s]['it']} {B[s]['it']}"
        + ('' if ok else f'\n    A {ea}\n    B {eb}'))
print(f'{same}/{len(set(A) & set(B))} identical excursion ends')
