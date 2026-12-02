"""How many 'not robust at dt/2' verdicts are the CERTIFIER blowing up?  For every coarse solve analysed by step_doubling.py (rows in
results/sd/p*.jsonl carry the dt/2 labels), replay the plan at dt/2 (robust_table.fine, as the labels) and record the free bodies' peak
angular speed and peak one-substep spin-up in the dt/2 replay vs the coarse rollout.  A replay is a CERTIFIER BLOW-UP if the dt/2 replay
reaches |w| > WB (25 rad/s) while the coarse rollout stays < WB.  Re-scores pose-robustness counting blow-up replays as 'unknown'.
usage: certifier_blowups.py OUT.jsonl SDROWS.jsonl ..."""
import os, sys, json, glob
D = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..')
for p in ('handoff_2026-11-23_bench/scripts', 'handoff_2026-11-25_mech/scripts', 'handoff_2026-11-27_diag/scripts',
          'handoff_2026-11-28_fixes/scripts', 'handoff_2026-11-29_tools/scripts', 'handoff_2026-11-30_allegro/scripts'):
  sys.path.insert(0, os.path.join(D, p))
import numpy as np
import bench_tasks as T, mech_tasks, diag_tasks, fix_tasks, tool_tasks
from simtools import sim_true
_argv = sys.argv; sys.argv = [_argv[0]]
import robust_table as RT
sys.argv = _argv
OUT = sys.argv[1]; WB = float(os.environ.get('WB', '25'))
PL = {'handoff_2026-11-30_allegro': os.path.join(D, 'handoff_2026-11-30_allegro/results/gpu/plans'),
      'handoff_2026-11-30b_allegro': os.path.join(D, 'handoff_2026-11-30b_allegro/results/gpu/plans')}
rows = [json.loads(l) for f in sys.argv[2:] for l in open(f)]
rows = [r for r in rows if r['coarse'] == r['coarse'] and r['coarse'] < 0.01]
done = set()
if os.path.exists(OUT):
  done = {(json.loads(l)['label'], json.loads(l)['task'], json.loads(l)['seed']) for l in open(OUT)}


def wstats(m, X):
  vw = [m.nq + int(m.jnt_dofadr[j]) + 3 for j in range(m.njnt) if int(m.jnt_type[j]) == 0]
  W = np.stack([np.linalg.norm(X[:, a:a + 3], axis=1) for a in vw], 1)
  W = np.where(np.isfinite(W), W, 1e9)
  return float(W.max()), int(W.max(1).argmax()), float(np.diff(W, axis=0).max())


for r in sorted(rows, key=lambda r: r['task']):
  k = (r['label'], r['task'], r['seed'])
  if k in done:
    continue
  f = None
  for P in PL.values():
    c = os.path.join(P, f"{r['label']}_{r['task']}_{r['seed']}.npz")
    if os.path.exists(c):
      f = c
  if f is None:
    continue
  us = np.load(f)['us']; t = T.TASKS[r['task']](r['seed'])
  X = np.asarray(sim_true(t, us)); tf = RT.fine(T.TASKS[r['task']], 2)(r['seed']); Xf = np.asarray(sim_true(tf, np.repeat(us, 2, 0)))
  wc, kc, jc = wstats(t.model, X); wf, kf, jf = wstats(tf.model, Xf)
  blow = (wf > WB) and (wc < WB)
  out = dict(label=r['label'], task=r['task'], seed=r['seed'], coarse=r['coarse'], pose_fine=r['pose_fine'], rest_fine=r['rest_fine'],
             w_coarse=wc, w_fine=wf, k_fine=kf / 2.0, jump_fine=jf, jump_coarse=jc, cert_blowup=bool(blow))
  with open(OUT, 'a') as fo:
    fo.write(json.dumps(out) + '\n')
  print(f"{'BLOWUP' if blow else 'ok    '} {k[0]:9s} {k[1]:28s} s{k[2]:<3d} pose@dt/2 {r['pose_fine']:.4f} | |w| coarse {wc:6.1f}  dt/2 {wf:8.1f} "
        f"(at coarse step {kf / 2:.0f}), dt/2 1-substep spin-up {jf:7.1f}", flush=True)
