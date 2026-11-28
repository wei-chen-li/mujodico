import sys, itertools, numpy as np, mujoco
sys.path.insert(0,'/storage/ice1/5/3/gchou3/mujodico-dev/mujodico_transfer_2026-11-24/mujodico-main-dev/mujodico/docs/handoff_2026-11-14/followup/scripts'); import hard_tasks
from mujodico.examples.benchmark_ippas import make_task
t=make_task('AllegroBallTableLarge',0); m=t.model; d=mujoco.MjData(m)
lo,hi=m.jnt_range[:16,0],m.jnt_range[:16,1]; u0=t.x_0[:16]
def trial(u):
    mujoco.mj_resetData(m,d); d.qpos[:]=t.x_0[:m.nq]
    m.opt.gravity[:]=[0,0,-9.81]
    for k in range(20): d.ctrl[:]=u0+(u-u0)*min(1,(k+1)/20); mujoco.mj_step(m,d)
    for k in range(10): mujoco.mj_step(m,d)
    p1=d.qpos[16:19].copy(); q1=d.qpos.copy()
    m.opt.gravity[:]=[0,0,9.81]
    for _ in range(60): mujoco.mj_step(m,d)
    m.opt.gravity[:]=[0,0,-9.81]
    return np.linalg.norm(d.qpos[16:19]-p1), np.linalg.norm(d.qvel[16:22]), q1
res=[]
for a,b,c,t0,t1,t2,t3 in itertools.product([50,70,90],[60,80,100],[30,60,90],[40,60,80],[90,120,140],[60,85],[40,70]):
    u=np.clip(np.deg2rad([0,a,b,c]*3+[t0,t1,t2,t3]),lo,hi)
    dr,v,_=trial(u); res.append((dr,v,[a,b,c,t0,t1,t2,t3]))
res.sort(key=lambda r:r[0])
print('held (<1cm, slow):',sum(r[0]<0.01 and r[1]<0.05 for r in res),'of',len(res))
for r in res[:8]: print('drift %.4f v %.3f'%(r[0],r[1]), r[2])
