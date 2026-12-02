"""Coarse-to-fine in time (2026-11-30): for each seed pick the best stored dt plan among <labels> (held metric over the last HELD_K+1
states of the true-law rollout), repeat each control n times, save as <out>_<fine task>_<seed>.npz (key us) for --from-us.
usage: upsample.py <plans dir> <task> <fine task> <n> <out label> <seeds a:b> <label> [<label> ...]"""
import os, sys
exec(open('mujodico/docs/handoff_2026-11-29_pace/scripts/carry_probe.py').read().split('D, lab, task, seeds')[0])
import simtools
D, task, ftask, n, out = sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4]), sys.argv[5]
a, b = map(int, sys.argv[6].split(':')); labs = sys.argv[7:]; K = int(os.environ.get('HELD_K', '5'))
for s in range(a, b):
  t = T.TASKS[task](s); best = None
  for lab in labs:
    f = os.path.join(D, f'{lab}_{task}_{s}.npz')
    if not os.path.exists(f): continue
    us = np.load(f)['us']; X = np.asarray(sim_true(t, us)); m = max(simtools.metric(t, x) for x in X[-K - 1:])
    if best is None or m < best[0]: best = (m, lab, us)
  if best is None: continue
  np.savez(os.path.join(D, f'{out}_{ftask}_{s}.npz'), us=np.repeat(best[2], n, 0))
  print(f's{s}: {best[1]} {best[0]:.4f}', flush=True)
