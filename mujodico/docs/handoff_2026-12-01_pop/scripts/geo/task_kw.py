"""per-seed planar-pinch model kwargs read from the MuJoCo task (mujodico venv): wrist start in the object's pinch plane
(object yaw wrapped to the nearest face pair), object rest height, lift. -> json {seed: {wy0, h_rest, lift, ya}}.
  python task_kw.py --task GripperCapsuleLift --seeds 0-19 --out results/geo/kw_cap.json"""
import os, sys, json, argparse
H = 'mujodico/docs'; sys.path.insert(0, os.path.join(H, 'handoff_2026-11-23_bench/scripts'))
import numpy as np
ap = argparse.ArgumentParser(); ap.add_argument('--task', required=True); ap.add_argument('--seeds', required=True); ap.add_argument('--out', required=True)
a = ap.parse_args()
import bench_tasks as T
from bench_tasks import _qpos_adr
lo, hi = map(int, a.seeds.split('-')); out = {}
for s in range(lo, hi + 1):
    t = T.TASKS[a.task](s); m = t.model; ad = _qpos_adr(m, 'cubeA'); pa = np.asarray(t.x_0[ad:ad + 3], float)
    q = t.x_0[ad + 3:ad + 7]; ya = 2 * np.arctan2(q[3], q[0]); ya -= np.round(ya / (np.pi / 2)) * (np.pi / 2)
    ey = np.array([-np.sin(ya), np.cos(ya)])
    w0 = np.asarray(t.u_ref, float)[:2] + np.asarray(getattr(t, 'u_offset', np.zeros(m.nu)), float)[:2]
    out[str(s)] = dict(wy0=float((w0 - pa[:2]) @ ey), h_rest=float(pa[2]), lift=float(t.x_goal[ad + 2] - pa[2]), ya=float(ya))
json.dump(out, open(a.out, 'w'), indent=0); print(a.task, list(out.items())[:2])
