"""usage: rows.py <log dir> [...]  -- one line per result row found in the logs; summary per label"""
import sys, glob, json, collections
import numpy as np
def geo(s):
    rng = np.random.default_rng(5000 + s)
    x = 0.10 + rng.uniform(-0.03, 0.03); y = 0.08 + rng.uniform(-0.03, 0.03)
    return x, y
R = collections.defaultdict(dict)
for d in sys.argv[1:]:
    for f in glob.glob(d + '/*.txt'):
        for l in open(f):
            if l.startswith('{'):
                r = json.loads(l); R[(r['label'], r['task'])][r['seed']] = r
for key in sorted(R):
    rs = R[key]
    print(key[0], key[1], 'n', len(rs), 'solved', sum(r['true_ok'] for r in rs.values()), 'lifted(r<0.3)', sum(r['true_goal'] < 0.3 for r in rs.values()))
    print('   ' + ' '.join(f"{s}:{r['true_goal']:.3f}{'*' if r['true_ok'] else ''}({r['handoff'][:2]}{r['ip_its']}/y{100 * geo(s)[1]:.0f})" for s, r in sorted(rs.items())))
