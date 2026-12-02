import os, sys
exec(open('mujodico/docs/handoff_2026-11-29_pace/scripts/carry_probe.py').read().split('D, lab, task, seeds')[0])
import pace_tasks, json
D = 'mujodico/docs/handoff_2026-11-29_pace/results/robust/plans'; K = int(os.environ.get('HELD_K', '10')); n = 2
rows = {}
for l in [l for f_ in ('c.jsonl', 'full.jsonl') for l in open('mujodico/docs/handoff_2026-11-29_pace/results/robust/' + f_)]:
  r = json.loads(l); rows[(r['label'], r['seed'])] = r
for spec in sys.argv[1:]:
  lab, task, seeds = spec.split(':')
  fname = task + f'F{n}T'
  if fname not in T.TASKS: pace_tasks.fine_tc(task, n)
  for s in map(int, seeds.split(',')):
    us = np.load(os.path.join(D, f'{lab}_{task}_{s}.npz'))['us']; tc = T.TASKS[task](s); tf = T.TASKS[fname](s); m = tc.model
    Qm, g = np.asarray(tc.metric_Q), np.asarray(tc.x_goal); met = lambda x: float(util.state_cost(Qm, g, x, tc.quaternion_w_idxs))
    jd, jw = [], []
    for a in range(m.nu):
      j = int(m.actuator_trnid[a, 0])
      if int(m.jnt_type[j]) in (2, 3): jd.append(m.nq + int(m.jnt_dofadr[j])); jw.append(1.0 if int(m.jnt_type[j]) == 2 else 0.1)
    rob = lambda x: float(np.sum(np.asarray(jw) * x[jd] ** 2))
    Xc = np.asarray(sim_true(tc, us)); Xf = np.asarray(sim_true(tf, np.repeat(us, n, 0)))[::n]
    h = lambda X, f: max(f(x) for x in X[-K - 1:])
    r = rows.get((lab, s), {})
    print(f"{lab} s{s}: task-only c {h(Xc, met):.4f} f {h(Xf, met):.4f} | +robot c {h(Xc, lambda x: met(x) + rob(x)):.4f} f {h(Xf, lambda x: met(x) + rob(x)):.4f}"
          f" | robot-only max c {h(Xc, rob):.4f} f {h(Xf, rob):.4f} | row true {r.get('true_goal', float('nan')):.4f} fine {r.get('fine_goal', float('nan')):.4f}", flush=True)
