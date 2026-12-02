import os, sys
exec(open('mujodico/docs/handoff_2026-11-29_pace/scripts/carry_probe.py').read().split('D, lab, task, seeds')[0])
for task in sys.argv[1].split(','):
  t = T.TASKS[task](0); m = t.model; n = 0; pairs = []
  for i in range(m.ngeom):
    for j in range(i + 1, m.ngeom):
      if m.geom_bodyid[i] == m.geom_bodyid[j]: continue
      if (m.geom_contype[i] & m.geom_conaffinity[j]) or (m.geom_contype[j] & m.geom_conaffinity[i]):
        ti, tj = sorted((int(m.geom_type[i]), int(m.geom_type[j])))
        k = {(0, 6): 4, (0, 2): 1, (2, 6): 1, (2, 2): 1, (0, 3): 2, (3, 6): 2, (6, 6): 4}.get((ti, tj), 1)
        n += k; pairs.append((mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, i), mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, j), k))
  print(f'{task}: {n} contacts over {len(pairs)} geom pairs')
