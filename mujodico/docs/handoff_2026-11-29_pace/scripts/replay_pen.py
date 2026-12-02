"""Replay every plan of <labels> (planned on <from task>) on <to task>: worst A-box vs block penetration over the rollout."""
import os, sys, glob
exec(open('mujodico/docs/handoff_2026-11-29_pace/scripts/carry_probe.py').read().split('D, lab, task, seeds')[0])
D, labs, src, dst = sys.argv[1:5]
t0 = T.TASKS[dst](0); m = t0.model; dd = mujoco.MjData(m); ft = np.zeros(6); ga, gb = m.geom('cubeA').id, m.geom('cubeB').id
worst = []
for lab in labs.split(','):
  for f in sorted(glob.glob(os.path.join(D, f'{lab}_{src}_*.npz'))):
    s = int(f.rsplit('_', 1)[1][:-4]); t = T.TASKS[dst](s); X = np.asarray(sim_true(t, np.load(f)['us']))
    pen = []
    for k in range(X.shape[0]):
      dd.qpos[:] = X[k, :m.nq]; mujoco.mj_kinematics(m, dd); pen.append(mujoco.mj_geomDistance(m, dd, ga, gb, 0.3, ft))
    worst.append((1e3 * min(pen), lab, s))
worst.sort(); print(f'{dst}: {len(worst)} plans; worst penetrations (mm):', [(round(w, 1), l, s) for w, l, s in worst[:6]],
  '| median of per-plan worst', round(float(np.median([w for w, _, _ in worst])), 1), flush=True)
