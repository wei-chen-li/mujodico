"""Write node_queue job files for HANDOFF_model_homotopy.md arms, round-robin over allocations.
usage: mh_jobs.py <wave-name> <jobid,jobid,...> <arm-spec-file>
arm-spec lines:  <label> <out.jsonl> <Task> <a:b> [ENV=VAL ...] [-- solver flags]
Writes scripts/jobs_<wave>_<jobid>.txt (one seed per line; lines ordered as the spec file, seeds interleaved)."""
import os, sys
HERE = os.path.dirname(os.path.abspath(__file__))
wave, jobs, spec = sys.argv[1], sys.argv[2].split(','), sys.argv[3]
lines = []
for l in open(spec):
  l = l.strip()
  if not l or l.startswith('#'):
    continue
  flags = ''
  if ' -- ' in l:
    l, flags = l.split(' -- ', 1)
  p = l.split()
  lab, out, task, rng = p[:4]; env = ' '.join(['JAX_PLATFORMS=cpu', 'LFV=bench'] + p[4:])
  a, b = (int(v) for v in rng.split(':'))
  for s in range(a, b):
    lines.append((s, f'{env} {task} {s}:{s + 1} {lab} {out} {flags}'.rstrip()))
out = {j: [] for j in jobs}
for i, (_, l) in enumerate(lines):
  out[jobs[i % len(jobs)]].append(l)
for j, ls in out.items():
  with open(os.path.join(HERE, f'jobs_{wave}_{j}.txt'), 'w') as fh:
    fh.write('\n'.join(ls) + '\n')
  print(j, len(ls))
