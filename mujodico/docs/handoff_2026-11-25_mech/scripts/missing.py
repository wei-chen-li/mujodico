"""usage: missing.py <jobfile> [...] -- per job line: label, seeds in SEEDS (or a:b), seeds without a result row in RESDIR/logs"""
import sys, re, glob, json, os
for jf in sys.argv[1:]:
  for line in open(jf):
    if not line.strip(): continue
    t = line.split(); env = dict(x.split('=', 1) for x in t if '=' in x and not x.startswith('--'))
    rest = [x for x in t if not ('=' in x and not x.startswith('--'))]
    task, rng, lab = rest[0], rest[1], rest[2]
    seeds = [int(v) for v in env['SEEDS'].split(',')] if 'SEEDS' in env else list(range(*map(int, rng.split(':'))))
    done = set()
    for f in glob.glob(os.path.join(env['RESDIR'], 'logs', '*.txt')):
      for l in open(f):
        if l.startswith('{'):
          r = json.loads(l)
          if r['label'] == lab and r['task'] == task: done.add(r['seed'])
    miss = [s for s in seeds if s not in done]
    print(f'{os.path.basename(jf)} {lab} {task} seeds {env.get("SEEDS", rng)} missing {miss}')
