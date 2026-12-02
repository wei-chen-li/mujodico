import os, sys
exec(open('mujodico/docs/handoff_2026-11-29_pace/scripts/stiff_test.py').read().split("print('default geom solref'")[0])
import simtools
plans = [('YK3L', 3, 'GripperBlockD30G3Y0H', 'block solve'), ('YK3A', 13, 'GripperBlockD30G3Y0H', 'fling (0.025)'),
         ('S1Shelf', 8, 'GripperCubeStackSymShelf15H', 'shelf solve'), ('DK3A', 6, 'GripperBlockD30G3H', 'block near-solve')]
for cname, tc, dr, rs, fc in [('current', None, None, False, None), ('dr2', 0.1, 2.0, False, None), ('tc0.02 dr2 refsafe-off + wrist 20N', 0.02, 2.0, True, 20.0)]:
  out = []
  for lab, s, task, what in plans:
    simtools._TRUE.clear(); t = variant(T.TASKS[task](s), tc, dr, rs, fc); m = t.model
    X = np.asarray(sim_true(t, np.load(os.path.join(DIR, f'{lab}_{task}_{s}.npz'))['us']))
    Qm, g = np.asarray(t.metric_Q), np.asarray(t.x_goal); met = [float(util.state_cost(Qm, g, x, t.quaternion_w_idxs)) for x in X[-6:]]
    out.append(f'{what}: held {max(met):.3f}')
  print(f'{cname:34s} | ' + ' | '.join(out), flush=True)
