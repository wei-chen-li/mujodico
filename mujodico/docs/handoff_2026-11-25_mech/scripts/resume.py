"""usage: resume.py <k processes> <out jobfile> <jobfile> [...] -- the seeds of the given job files' lines that have no result row
yet (RESDIR/logs), regrouped into k lines; DUMP / DUMP_KINDS dropped (2026-11-26: scratch quota), out jsonl = <label>_r.jsonl"""
import sys, glob, json, os
k = int(sys.argv[1]); out = sys.argv[2]
todo = {}   # (env without SEEDS/DUMP, task, label, flags) -> missing seeds
for jf in sys.argv[3:]:
  for line in open(jf):
    if not line.strip(): continue
    t = line.split(); envs = [x for x in t if '=' in x and not x.startswith('--')]
    rest = [x for x in t if x not in envs]
    env = dict(x.split('=', 1) for x in envs)
    task, rng, lab = rest[0], rest[1], rest[2]; flags = rest[4:]
    seeds = [int(v) for v in env['SEEDS'].split(',')] if 'SEEDS' in env else list(range(*map(int, rng.split(':'))))
    done = set()
    for f in glob.glob(os.path.join(env['RESDIR'], 'logs', '*.txt')):
      for l in open(f):
        if l.startswith('{'):
          try: r = json.loads(l)
          except Exception: continue
          if r['label'] == lab and r['task'] == task: done.add(r['seed'])
    keep = ' '.join(f'{a}={b}' for a, b in env.items() if a not in ('SEEDS', 'DUMP', 'DUMP_KINDS'))
    key = (keep, task, lab, ' '.join(flags))
    todo.setdefault(key, [])
    todo[key] += [s for s in seeds if s not in done and s not in todo[key]]
lines = []
for (keep, task, lab, flags), miss in todo.items():
  if not miss: continue
  n = min(k, len(miss))
  for i in range(n):
    ss = miss[i::n]
    lines.append(f'{keep} SEEDS={",".join(map(str, ss))} {task} {ss[0]}:96 {lab} {lab}_r.jsonl {flags}')
open(out, 'w').write('\n'.join(lines) + '\n')
print(out, len(lines), 'lines;', {k_[2]: len(v) for k_, v in todo.items()})
