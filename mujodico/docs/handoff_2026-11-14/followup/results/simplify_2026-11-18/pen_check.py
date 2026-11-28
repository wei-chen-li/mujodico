"""Penetration of every finger geom (colliding AND visual-only) into the ball over saved trajectories."""
import sys, glob, numpy as np, mujoco
sys.path.insert(0, '/storage/ice1/5/3/gchou3/mujodico-dev/mujodico_transfer_2026-11-24/mujodico-main-dev/mujodico/docs/handoff_2026-11-14/followup/scripts')
import hard_tasks  # noqa
from mujodico.examples.benchmark_ippas import make_task
d, lab, tasks = sys.argv[1], sys.argv[2], sys.argv[3:]
for T in tasks:
  t = make_task(T, 0); m = t.model; dat = mujoco.MjData(m)
  ball = [g for g in range(m.ngeom) if m.body(m.geom_bodyid[g]).name == 'object' and m.geom_contype[g]][0]
  R = float(m.geom_size[ball, 0])
  others = [g for g in range(m.ngeom) if m.body(m.geom_bodyid[g]).name != 'object' and m.geom_bodyid[g] != 0]
  if T == tasks[0]:
    print('ball radius', R)
    for g in others:
      print(f'  geom {g:3d} body={m.body(m.geom_bodyid[g]).name:14s} type={int(m.geom_type[g])} collide={bool(m.geom_contype[g] or m.geom_conaffinity[g])} size={np.round(m.geom_size[g],3)}')
  for f in sorted(glob.glob(f'{d}/{lab}_{T}_*.npz'), key=lambda p: int(p.split('_')[-1][:-4])):
    seed = int(f.split('_')[-1][:-4]); xs = np.load(f)['xs']
    worst = {}
    ft = np.zeros(6)
    for i, x in enumerate(xs):
      dat.qpos[:] = x[:m.nq]; mujoco.mj_forward(m, dat)
      for g in others:
        dist = mujoco.mj_geomDistance(m, dat, ball, g, 0.05, ft)
        # body-origin depth as a fallback for mesh/unsupported pairs
        dc = np.linalg.norm(dat.geom_xpos[g] - dat.geom_xpos[ball]) - R
        k = (m.body(m.geom_bodyid[g]).name, bool(m.geom_contype[g] or m.geom_conaffinity[g]))
        v = min(dist, worst.get(k, (9, 0, 9))[0]); 
        if dist <= worst.get(k, (9, 0, 9))[0]: worst[k] = (dist, i, dc)
    bad = sorted([(v[0], k, v[1], v[2]) for k, v in worst.items()])[:5]
    print(T, seed, ' | '.join(f'{k[0]}{"*" if k[1] else ""} {100*v:.2f}cm@{i} ctr{100*dc:.1f}' for v, k, i, dc in bad))
