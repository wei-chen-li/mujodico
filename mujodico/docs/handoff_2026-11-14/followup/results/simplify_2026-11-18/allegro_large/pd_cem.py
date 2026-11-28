import sys, numpy as np, mujoco
sys.path.insert(0,'/storage/ice1/5/3/gchou3/mujodico-dev/mujodico_transfer_2026-11-24/mujodico-main-dev/mujodico/docs/handoff_2026-11-14/followup/scripts'); import hard_tasks
from mujodico.examples.benchmark_ippas import make_task
t=make_task('AllegroBallTableLarge',0); m=t.model; d=mujoco.MjData(m)
lo,hi=m.jnt_range[:16,0],m.jnt_range[:16,1]; u0=t.x_0[:16]
def trial(u, T_flip=60):
    mujoco.mj_resetData(m,d); d.qpos[:]=t.x_0[:m.nq]
    m.opt.gravity[:]=[0,0,-9.81]
    for k in range(30): d.ctrl[:]=u0+(u-u0)*min(1,(k+1)/20); mujoco.mj_step(m,d)
    p1=d.qpos[16:19].copy()
    if np.linalg.norm(p1-t.x_0[16:19])>0.04: m.opt.gravity[:]=[0,0,-9.81]; return 10+np.linalg.norm(p1-t.x_0[16:19]), None
    m.opt.gravity[:]=[0,0,9.81]
    for _ in range(T_flip): mujoco.mj_step(m,d)
    m.opt.gravity[:]=[0,0,-9.81]
    return min(np.linalg.norm(d.qpos[16:19]-p1),5)+0.1*np.linalg.norm(d.qvel[16:22]), p1
rng=np.random.default_rng(0); mu=u0.copy(); sd=np.full(16,0.4); best=(np.inf,None)
for it in range(25):
    U=np.clip(mu+sd*rng.standard_normal((80,16)),lo,hi)
    J=np.array([trial(u)[0] for u in U]); el=U[np.argsort(J)[:10]]
    if J.min()<best[0]: best=(J.min(),U[np.argmin(J)].copy())
    mu=el.mean(0); sd=np.maximum(0.7*sd+0.3*el.std(0),0.03)
    print(it,'best %.4f'%J.min(),'elite mean %.3f'%np.sort(J)[:10].mean(),flush=True)
np.save('/tmp/claude-1000/-home-gchou-PycharmProjects-mujodico-main-dev-mujodico/cb549af0-a1b1-4f17-9707-58c359c2cafc/scratchpad/pd_grasp_u.npy',best[1])
print('best',best[0],'u deg',np.rad2deg(best[1]).round(0).tolist())
