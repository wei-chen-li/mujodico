import os, sys, pickle
H='mujodico/docs'
for d in ('handoff_2026-11-25_mech/scripts','handoff_2026-11-27_diag/scripts','handoff_2026-11-28_fixes/scripts','handoff_2026-11-28_r3/scripts'):
    sys.path.insert(0, os.path.join(H,d))
import numpy as np, mujoco
import mechlib as M
import diag_tasks, fix_tasks, r3_tasks  # noqa
from simtools import sim_true
T=M.T
f, task, its = sys.argv[1], sys.argv[2], [int(v) for v in sys.argv[3].split(',')]
recs=pickle.load(open(f,'rb')); seed=recs[0]['seed']
t=T.TASKS[task](seed); m=t.model
print('nq',m.nq,'nu',t.nu,[m.joint(j).name for j in range(m.njnt)])
dd=mujoco.MjData(m)
def pads(X):
    out=[]
    for x in X:
        dd.qpos[:]=x[:m.nq]; mujoco.mj_kinematics(m,dd)
        out.append(np.r_[dd.geom_xpos[m.geom('pad0').id], dd.geom_xpos[m.geom('padr0').id]])
    return np.array(out)
for r in recs:
    if r['kind']=='ip' and int(r['it']) in its:
        X=np.asarray(r['X']); U=np.asarray(r['Uro'])[:,:t.nu]
        Xr=sim_true(t,U)
        pi, pr = pads(X), pads(Xr)
        d=1e3*np.linalg.norm(pi-pr,axis=1).reshape(-1)
        print(f"it {int(r['it'])} r {float(r['r']):.3f} pad0 |iter-roll| mm k=10,30,50,70,90:", np.round(1e3*np.linalg.norm(pi[:,:3]-pr[:,:3],axis=1)[[10,30,50,70,90]],1),
              'wrist z iter/roll k90:', np.round(1e3*pi[90,2],1), np.round(1e3*pr[90,2],1))
