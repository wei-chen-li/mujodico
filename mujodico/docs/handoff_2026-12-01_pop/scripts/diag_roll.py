import os, sys
exec(open('mujodico/docs/handoff_2026-12-01_pop/scripts/xfer_allegro.py').read().split('def main():')[0])
import tgate_patch, truestep_patch
tgate_patch.enable(0.5e-3, 'true'); truestep_patch.enable()
import bench_tasks as T, mech_tasks, diag_tasks, fix_tasks, r3_tasks, loc_tasks, pace_tasks, tool_tasks, clean_tasks  # noqa
from simtools import sim_true
TK = os.environ['TASK']; s = int(os.environ['SEED']); t = T.TASKS[TK](s); on, yaw = obj_of(t)
us = np.load(os.environ['US'])['us']; X = np.asarray(sim_true(t, us)); a = T._qpos_adr(t.model, on)
ex = np.array([np.cos(yaw), np.sin(yaw)])
def ang(q0, q1):
    return 2 * np.degrees(np.arccos(min(1, abs(float(np.dot(q0, q1))))))
for k in range(50, 101, 5):
    d = X[k, a:a + 2] - X[0, a:a + 2]
    print(f'k{k}: across {1e3 * d @ ex:+6.1f} mm, along {1e3 * (d @ np.array([-ex[1], ex[0]])):+6.1f} mm, z {X[k, a + 2]:.3f}, rotation since start {ang(X[0, a+3:a+7], X[k, a+3:a+7]):6.1f} deg')
