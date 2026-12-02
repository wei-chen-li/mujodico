"""Per-arm audit of stored plans under the true law: class (classify.classify), held metric, peak cube speed, worst A-vs-block
penetration.  A solve counts as CLEAN only if max penetration <= 5 mm and peak cube speed < 1 m/s.
usage: audit.py <plans dir> <judge Task> <label>[:<plan Task>] ...   (plan Task defaults to the judge Task)"""
import os, sys, glob, json
exec(open('mujodico/docs/handoff_2026-11-29_pace/scripts/carry_probe.py').read().split('D, lab, task, seeds')[0])
import runpy
CL = runpy.run_path('mujodico/docs/handoff_2026-11-27_diag/scripts/classify.py', run_name='lib')
D, judge = sys.argv[1], sys.argv[2]
for spec in sys.argv[3:]:
  lab, ptask = (spec.split(':') + [judge])[:2]
  rows = []
  for f in sorted(glob.glob(os.path.join(D, f'{lab}_{ptask}_*.npz')), key=lambda p: int(p.rsplit('_', 1)[1][:-4])):
    s = int(f.rsplit('_', 1)[1][:-4]); t = T.TASKS[judge](s); m = t.model; us = np.load(f)['us']
    r = CL['classify'](t, us, K=int(os.environ.get('HELD_K', '10')))
    X = np.asarray(sim_true(t, us)); va = m.nq + int(m.jnt_dofadr[m.joint('cubeA').id]); vmax = float(np.max(np.linalg.norm(X[:, va:va + 3], axis=1)))
    pen = 0.0
    if 'cubeB' in [m.geom(i).name for i in range(m.ngeom)]:
      dd = mujoco.MjData(m); ft = np.zeros(6); ga, gb = m.geom('cubeA').id, m.geom('cubeB').id
      for k in range(X.shape[0]):
        dd.qpos[:] = X[k, :m.nq]; mujoco.mj_kinematics(m, dd); pen = min(pen, mujoco.mj_geomDistance(m, dd, ga, gb, 0.3, ft))
    clean = (-pen * 1e3 <= 5) and vmax < 1.0
    rows.append(dict(seed=s, cls=r['cls'], held=r['held'], mT=r['mT'], vmax=vmax, pen=-1e3 * pen, clean=clean))
  n = len(rows); solved = [x for x in rows if x['cls'].startswith('SOLVED-HELD') or x['cls'].startswith('SOLVED-PERSIST')]
  cs = {}
  for x in rows: cs[x['cls']] = cs.get(x['cls'], 0) + 1
  print(f"== {lab} (judge {judge}): n {n} | solved(held/persist) {len(solved)}, CLEAN {sum(x['clean'] for x in solved)} | classes {cs} | "
        f"vmax>1: {sum(x['vmax'] > 1 for x in rows)}, pen>10mm: {sum(x['pen'] > 10 for x in rows)} | best held "
        + ', '.join(f"s{x['seed']}:{x['held']:.3f}{'' if x['clean'] else '*'}" for x in sorted(rows, key=lambda x: x['held'])[:4]), flush=True)
  json.dump(rows, open(os.path.join(D, '..', f'audit_{lab}.json'), 'w'))
