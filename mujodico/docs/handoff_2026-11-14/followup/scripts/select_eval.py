"""Offline evaluation of start subsets x selection rules from rows with per_start.
usage: select_eval.py rows.jsonl"""
import sys, json, itertools, collections

rows = [json.loads(l) for l in open(sys.argv[1])]
rows = [r for r in rows if r.get('per_start')]
TOL = 0.01

def key_obj(p, s): return p['objective']
def key_cons(p, s): return (not s['consistent'], p['objective'])
def key_replay(p, s): return p['objective_replay']
RULES = dict(objective=key_obj, consistent_first=key_cons, replay_objective=key_replay)

SUBSETS = {'H2O {0,1}': (0, 1), 'H3 {0,1,2}': (0, 1, 2), '{0,1,3,4}': (0, 1, 3, 4),
           '{0,1,2,3}': (0, 1, 2, 3), 'all5': (0, 1, 2, 3, 4)}

by_task = collections.defaultdict(list)
for r in rows: by_task[r['task']].append(r)
for t, R in sorted(by_task.items()):
    print(f'== {t} ({len(R)} seeds)   cells: plan / open-loop true / TVLQR true')
    for sn, sub in SUBSETS.items():
        cells = []
        for rn, kf in RULES.items():
            c = [0, 0, 0]
            for r in R:
                ps, ss = r['per_start'], r['starts']
                i = min(sub, key=lambda j: kf(ps[j], ss[j]))
                p = ps[i]
                c[0] += p['goal'] < TOL; c[1] += p['true_goal'] < TOL; c[2] += p['lqr_goal'] < TOL
            cells.append(f'{rn}: {c[0]:2d}/{c[1]:2d}/{c[2]:2d}')
        orc = [sum(min(r['per_start'][j][k] for j in sub) < TOL for r in R)
               for k in ('goal', 'true_goal', 'lqr_goal')]
        print(f'  {sn:12s} ' + '  '.join(cells) + f'  oracle: {orc[0]:2d}/{orc[1]:2d}/{orc[2]:2d}')
    print('  per-start solo:', ['%d/%d/%d' % tuple(sum(r['per_start'][j][k] < TOL for r in R)
                                                  for k in ('goal', 'true_goal', 'lqr_goal'))
                                for j in range(len(R[0]['per_start']))])
