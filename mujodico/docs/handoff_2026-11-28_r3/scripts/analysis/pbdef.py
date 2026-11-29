import os, sys, pickle
H='mujodico/docs'
for d in ('handoff_2026-11-25_mech/scripts','handoff_2026-11-27_diag/scripts','handoff_2026-11-28_fixes/scripts','handoff_2026-11-28_r3/scripts'):
    sys.path.insert(0, os.path.join(H,d))
import numpy as np, mujoco
import mechlib as M
import diag_tasks, fix_tasks, r3_tasks  # noqa
from simtools import sim_true
T=M.T
f, task = sys.argv[1], sys.argv[2]; its=None if len(sys.argv)<4 else [int(v) for v in sys.argv[3].split(',')]
recs=pickle.load(open(f,'rb')); seed=recs[0]['seed']
t=T.TASKS[task](seed); m=t.model; a=T._qpos_adr(m,'cubeA')
for r in recs:
    if r['kind']!='ip': continue
    it=int(r['it'])
    if its and it not in its: continue
    if not its and it%20: continue
    X=np.asarray(r['X']); U=np.asarray(r['Uro'])[:,:t.nu]; Xr=sim_true(t,U)
    dA=1e3*np.linalg.norm(X[:,a:a+3]-Xr[:,a:a+3],axis=1)
    print(f"it {it:3d} p {float(r['p']):.3f} r {float(r['r']):.3f} | cubeA iter disp {1e3*np.linalg.norm(X[-1,a:a+3]-X[0,a:a+3]):6.1f} mm, rollout disp {1e3*np.linalg.norm(Xr[-1,a:a+3]-Xr[0,a:a+3]):6.1f} mm, max|iter-roll| {dA.max():6.1f} mm")
