import os, sys
sys.argv += []
exec(open('mujodico/docs/handoff_2026-12-01_pop/scripts/xfer_allegro.py').read().split('def main():')[0])
import tgate_patch, truestep_patch
tgate_patch.enable(0.5e-3, 'true'); truestep_patch.enable()
import bench_tasks as T, mech_tasks, diag_tasks, fix_tasks, r3_tasks, loc_tasks, pace_tasks, tool_tasks, clean_tasks  # noqa
import handik as HK
from simtools import sim_true, metric
TK = os.environ.get('TASK', 'AllegroBBarLift20H'); s = int(os.environ.get('SEED', '0')); task = T.TASKS[TK](s); m = task.model
z = np.load(os.environ.get('PLAN', 'mujodico/docs/handoff_2026-12-01_pop/results/e6_wit_s0.npz'))
us, info = build_us(task, z['X'][0], z['U'][0]); print(info, 'tk grasp', info['t0'])
if os.environ.get('US'): us = np.load(os.environ['US'])['us']; print('using', os.environ['US'])
tf = fine_alg(TK, 2)(s)
Xc = np.asarray(sim_true(task, us)); Xf = np.asarray(sim_true(tf, np.repeat(us, 2, 0)))[::2]
on_, _ = obj_of(task); ad = T._qpos_adr(m, on_); fa = T._qpos_adr(m, 'ffj0'); wa = T._qpos_adr(m, 'wx')
d = mujoco.MjData(m); g = {f: HK.tip_geom(m, f) for f in ('ff', 'th')}
def tips(x):
    d.qpos[:] = x[:m.nq]; mujoco.mj_kinematics(m, d)
    b = d.xpos[m.body(on_).id]
    return [np.linalg.norm((d.geom_xpos[g[f]] - b)[[0, 2]]) - 0.015 - 0.012 for f in ('ff', 'th')]
for k in range(0, 151, 10):
    a, b = tips(Xc[k]), tips(Xf[k])
    print(f'k{k:3d} dt: bar z {Xc[k, ad+2]:.3f} gaps ff/th {a[0]*1e3:5.1f} {a[1]*1e3:5.1f} mm wz {Xc[k, wa+2]:.3f} ffj1 {Xc[k, fa+1]:.2f} thj1 {Xc[k, fa+13]:.2f}'
          f' || dt/2: bar z {Xf[k, ad+2]:.3f} gaps {b[0]*1e3:5.1f} {b[1]*1e3:5.1f} wz {Xf[k, wa+2]:.3f} ffj1 {Xf[k, fa+1]:.2f} thj1 {Xf[k, fa+13]:.2f}  tgt ffj1 {us[min(k,149), 6+1]:.2f}')
