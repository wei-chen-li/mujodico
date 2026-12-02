import sys, os; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, mujoco
from scene import Scene, load_task
S = Scene(load_task('GripperCubeLift', int(sys.argv[2]) if len(sys.argv) > 2 else 40)); m = S.m; d = mujoco.MjData(m)
us = np.load(sys.argv[1])['us']; x0 = np.asarray(S.task.x_0, float)
d.qpos[:] = x0[:m.nq]; d.qvel[:] = x0[m.nq:m.nq+m.nv] if len(x0) >= m.nq+m.nv else 0
names=[m.actuator(i).name for i in range(m.nu)]; print(names, 'dt', m.opt.timestep, 'kp', m.actuator_gainprm[:,0], 'forcerange', m.actuator_forcerange.tolist())
oa = S.objects[0]['qadr']; og = set(S.objects[0]['geoms'])
for k,u in enumerate(us):
    d.ctrl[:] = u; mujoco.mj_step(m, d)
    fn = 0; ncon=0
    for c in range(d.ncon):
        con = d.contact[c]
        if (con.geom1 in og) != (con.geom2 in og):
            other = con.geom2 if con.geom1 in og else con.geom1
            if m.body_weldid[m.geom_bodyid[other]] == 0: continue
            f = np.zeros(6); mujoco.mj_contactForce(m, d, c, f); fn += f[0]; ncon+=1
    if k >= 20 and k % 4 == 0: print(k, 'ctrl', np.round(u,3).tolist(), 'act', np.round(d.actuator_length,3).tolist(), 'actF', np.round(d.actuator_force,1).tolist(), 'cube z', round(d.qpos[oa+2],3), 'pad-cube fn', round(fn,2), ncon)
print('mass', S.objects[0]['mass'], 'friction', m.geom_friction[list(og)[0]])
