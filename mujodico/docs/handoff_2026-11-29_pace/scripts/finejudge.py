"""Robustness of stored plans: held metric under the plan's own dt vs the SAME controls at dt/n (each held n steps).
usage: finejudge.py <plans dir> <n> <label>:<Task>:<seeds,comma> ...   (held window K = HELD_K coarse steps, default 5)"""
import os, sys
exec(open('mujodico/docs/handoff_2026-11-29_pace/scripts/carry_probe.py').read().split('D, lab, task, seeds')[0])
import simtools, pace_tasks
D, n = sys.argv[1], int(sys.argv[2]); K = int(os.environ.get('HELD_K', '5'))
for spec in sys.argv[3:]:
  lab, task, seeds = spec.split(':')
  tcm = os.environ.get('FJ_TC') == '1'   # 2026-11-30: contact-consistent fine task (solref tc floored at 2 * base dt)
  fname = task + (f'F{n}T' if tcm else f'F{n}')
  if fname not in T.TASKS: (pace_tasks.fine_tc if tcm else pace_tasks.fine)(task, n)
  out = []
  for s in map(int, seeds.split(',')):
    f = os.path.join(D, f'{lab}_{task}_{s}.npz')
    if not os.path.exists(f): continue
    us = np.load(f)['us']; tc = T.TASKS[task](s); tf = T.TASKS[fname](s)
    Qm, g = np.asarray(tc.metric_Q), np.asarray(tc.x_goal); met = lambda x: float(util.state_cost(Qm, g, x, tc.quaternion_w_idxs))
    Xc = np.asarray(sim_true(tc, us)); Xf = np.asarray(sim_true(tf, np.repeat(us, n, 0)))[::n]
    hc = max(met(x) for x in Xc[-K - 1:]); hf = max(met(x) for x in Xf[-K - 1:])
    out.append(f's{s}: {hc:.4f} -> {hf:.4f}{"  ROBUST" if hc < 0.01 and hf < 0.01 else ("  FRAGILE" if hc < 0.01 else "")}')
  print(f'{lab} ({task}, dt/{n}{" tc-fixed" if tcm else ""}): ' + ' | '.join(out), flush=True)
