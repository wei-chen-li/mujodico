"""per-seed settings of the Allegro tool-lift tasks for the planar model (mujodico venv): handle radius / axis height / tool
mass / support law, the wrist start in the pinch plane through the handle centre (yaw = the tool's start yaw).
  python tool_kw.py --task AllegroPenBoardLift --seeds 0-19 --out results/geo/kw_pen.json"""
import os, sys, json, argparse
for d in ('handoff_2026-11-23_bench/scripts', 'handoff_2026-11-25_mech/scripts', 'handoff_2026-11-27_diag/scripts', 'handoff_2026-11-28_fixes/scripts',
          'handoff_2026-11-29_tools/scripts', 'handoff_2026-11-30_allegro/scripts'):
    sys.path.insert(0, os.path.join('mujodico/docs', d))
import numpy as np
ap = argparse.ArgumentParser(); ap.add_argument('--task', required=True); ap.add_argument('--seeds', required=True); ap.add_argument('--out', required=True)
a = ap.parse_args()
import bench_tasks as T, tool_tasks  # noqa
SPEC = {'pen': dict(geom='pen_barrel', off=0.0, support='roll'), 'brush': dict(geom='br_handle', off=0.0, support='slide'),
        'spatula': dict(geom='sp_handle', off=-0.09, support='slide')}
lo, hi = map(int, a.seeds.split('-')); out = {}
for s in range(lo, hi + 1):
    t = T.TASKS[a.task](s); m = t.model
    tb = next(b for b in SPEC if any(m.body(i).name == b for i in range(m.nbody))); sp = SPEC[tb]
    ad = T._qpos_adr(m, tb); p = np.asarray(t.x_0[ad:ad + 3]); q = t.x_0[ad + 3:ad + 7]; yaw = 2 * np.arctan2(q[3], q[0])
    ex = np.array([np.cos(yaw), np.sin(yaw)]); ey = np.array([-np.sin(yaw), np.cos(yaw)])
    g = m.geom(sp['geom']); gp = np.asarray(m.geom_pos[g.id]); grasp = p[:2] + ey * sp['off']
    w0 = (np.asarray(t.u_ref, float) + np.asarray(getattr(t, 'u_offset', np.zeros(m.nu)), float))[:3]
    out[str(s)] = dict(obj=tb, r_bar=float(m.geom_size[g.id][0]), bar_z=float(p[2] + gp[2]), mass=float(m.body_subtreemass[m.body(tb).id]),
                       support=sp['support'], wy0=float((w0[:2] - grasp) @ ex), wz0=float(w0[2]), yaw=float(yaw))
json.dump(out, open(a.out, 'w'), indent=0); print(a.task, out['0'])
