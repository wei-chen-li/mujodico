"""per-seed cube-stack settings (mujodico venv): goal of A in A's initial frame (B's top), required yaw change of A.
  python stack_kw.py --seeds 0-19 --out results/geo/kw_stack.json"""
import os, sys, json, argparse
sys.path.insert(0, 'mujodico/docs/handoff_2026-11-23_bench/scripts')
import numpy as np
ap = argparse.ArgumentParser(); ap.add_argument('--seeds', required=True); ap.add_argument('--out', required=True); ap.add_argument('--task', default='GripperCubeStack')
a = ap.parse_args()
import bench_tasks as T
from bench_tasks import _qpos_adr
lo, hi = map(int, a.seeds.split('-')); out = {}
yawq = lambda q: 2 * np.arctan2(q[3], q[0])
for s in range(lo, hi + 1):
    t = T.TASKS[a.task](s); m = t.model; ad = _qpos_adr(m, 'cubeA')
    pa = np.asarray(t.x_0[ad:ad + 3]); pg = np.asarray(t.x_goal[ad:ad + 3]); ya = yawq(t.x_0[ad + 3:ad + 7]); yg = yawq(t.x_goal[ad + 3:ad + 7])
    c, s_ = np.cos(ya), np.sin(ya); d = pg[:2] - pa[:2]; dl = np.array([c * d[0] + s_ * d[1], -s_ * d[0] + c * d[1]])
    dy = (yg - ya + np.pi) % (2 * np.pi) - np.pi
    out[str(s)] = dict(gx=float(dl[0]), gy=float(dl[1]), gz=float(pg[2] - pa[2]), dyaw=float(dy), ya=float(ya))
json.dump(out, open(a.out, 'w'), indent=0); print(list(out.items())[:2])
