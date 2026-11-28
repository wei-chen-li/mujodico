import sys, glob, copy, numpy as np, mujoco
sys.path.insert(0,'/storage/ice1/5/3/gchou3/mujodico-dev/mujodico_transfer_2026-11-24/mujodico-main-dev/mujodico/docs/handoff_2026-11-14/followup/scripts'); import hard_tasks
from mujodico.examples.benchmark_ippas import make_task
from mujodico.examples.methods import IppasLiftedMultipleShooting
SP='/tmp/claude-1000/-home-gchou-PycharmProjects-mujodico-main-dev-mujodico/cb549af0-a1b1-4f17-9707-58c359c2cafc/scratchpad'
def variant(mass, g, kp=1.0):
    t=make_task('AllegroBallTableLarge',0); m=copy.deepcopy(t.model)
    b=m.body('object').id; s=mass/m.body_mass[b]; m.body_mass[b]*=s; m.body_inertia[b]*=s
    m.opt.gravity[:]=[0,0,g]
    if kp!=1.0:
        m.actuator_gainprm[:16,0]=kp; m.actuator_biasprm[:16,1]=-kp; m.actuator_forcelimited[:16]=1; m.actuator_forcerange[:16]=[-0.7,0.7]
    object.__setattr__(t,'model',m); object.__setattr__(t,'horizon',30); return t
cands={'x0':None}
for f in sorted(glob.glob(SP+'/pd_grasp_u_*.npy')): cands[f.split('pd_grasp_u_')[1][:-4]]=np.load(f)
for mass,kp in [(0.526,1.0),(0.1,1.0),(0.1,3.0)]:
    tn=variant(mass,-9.81,kp); tr=variant(mass,9.81,kp)
    mn=IppasLiftedMultipleShooting(tn); mr=IppasLiftedMultipleShooting(tr)
    u0=tn.x_0[:16]
    for name,u in cands.items():
        if u is None: u=u0
        U=np.stack([u0+(u-u0)*min(1,(k+1)/20) for k in range(30)])
        x1,_=mn.rollout(tn.x_0,U,0.0)
        x2,_=mr.rollout(x1[-1],np.tile(u,(30,1)),0.0)
        p1=x1[-1,16:19]; dr=np.linalg.norm(x2[:,16:19]-p1,axis=1)
        print(f'mass {mass} kp {kp} cand {name:16s} squeeze-shift {100*np.linalg.norm(p1-tn.x_0[16:19]):5.1f} cm  drift after flip: 0.5s {100*dr[10]:6.1f} cm  1.5s {100*dr[-1]:7.1f} cm',flush=True)
