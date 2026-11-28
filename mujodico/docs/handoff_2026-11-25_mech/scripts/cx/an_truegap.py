"""Plan vs true rollout of one dumped first-exploration iterate: per stage, cube pose (plan / MuJoCo C rollout of the same controls) and pad
gaps along both.  usage: truegap.py label dir seed it"""
import sys, os, pickle, importlib.util
S_=os.path.dirname(os.path.abspath(__file__)); av=sys.argv; sys.argv=[av[0]]
spec=importlib.util.spec_from_file_location('blow', S_+'/an_feas.py'); blow=importlib.util.module_from_spec(spec); spec.loader.exec_module(blow)
import numpy as np, mujoco
import simtools
T=blow.T
lab,dr,seed,it=av[1],av[2],int(av[3]),int(av[4])
recs=[r for r in pickle.load(open(f'{blow.R}/{dr}/{lab}_{seed}.pkl','rb')) if r['kind']=='ip']
q=[r for r in recs if int(r['it'])==it][0]
t=T.TASKS['GripperCubeLift'](seed); m=t.model; d=mujoco.MjData(m); nq=m.nq
a=T._qpos_adr(m,'cubeA'); w=T._qpos_adr(m,'wx'); jl=T._qpos_adr(m,'jl'); jr=T._qpos_adr(m,'jr')
X=np.asarray(q['X']); U=np.asarray(q['Uro'])
Xc=np.asarray(simtools.sim_c(t,U))
print('plan p', float(q['p']), 'true r (dump)', float(q['r']), '| C-rollout metric', simtools.metric(t,Xc[-1]))
gid=[m.geom(n).id for n in blow.PADS]; bid=m.body('cubeA').id
def info(x):
    d.qpos[:]=x[:nq]; mujoco.mj_kinematics(m,d)
    Rc=d.xmat[bid].reshape(3,3); pc=d.xpos[bid]
    fs=[blow.feat(Rc.T@(d.geom_xpos[g]-pc)) for g in gid]
    tilt=np.degrees(np.arccos(np.clip(Rc[2,2],-1,1))); yaw=np.degrees(np.arctan2(Rc[1,0],Rc[0,0]))
    return [1e3*f[0] for f in fs], 1e3*(pc-t.x_0[a:a+3]), tilt, yaw
print(' k | PLAN: wrist z  jaws   pad gaps(mm) L0 L1 R0 R1   cube dxyz(mm) tilt | TRUE: wrist z jaws  pad gaps     cube dxyz  tilt yaw-yaw0')
y0=info(t.x_0)[3]
for k in range(0,X.shape[0],2):
    g,dp,tl,yw=info(X[k]); g2,dp2,tl2,yw2=info(Xc[k])
    print(f"{k:2d} | {1e3*X[k,w+2]:5.0f} {1e3*X[k,jl]:3.0f},{1e3*X[k,jr]:3.0f}  {g[0]:5.1f} {g[1]:5.1f} {g[2]:5.1f} {g[3]:5.1f}   {dp[0]:5.1f} {dp[1]:5.1f} {dp[2]:5.1f} {tl:4.1f} | {1e3*Xc[k,w+2]:5.0f} {1e3*Xc[k,jl]:3.0f},{1e3*Xc[k,jr]:3.0f}  {g2[0]:5.1f} {g2[1]:5.1f} {g2[2]:5.1f} {g2[3]:5.1f}   {dp2[0]:6.1f} {dp2[1]:6.1f} {dp2[2]:6.1f} {tl2:5.1f} {yw2-y0:6.1f}")
