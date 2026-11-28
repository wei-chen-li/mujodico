"""World-aligned top view centred on the cube's start: pads (lower sphere) at the END stage across first-exploration iterates,
plus the last iterate's whole stage trajectory. usage: top.py out.png label:dir:seed ..."""
import sys, os, pickle
os.environ['JAX_PLATFORMS']='cpu'
H='mujodico/docs'
for d in ('handoff_2026-11-23_bench/scripts','handoff_2026-11-24_pace/scripts','handoff_2026-11-22/scripts','handoff_2026-11-14/followup/scripts','handoff_2026-11-25_mech/scripts'):
    sys.path.insert(0, os.path.join(H,d))
import numpy as np, mujoco
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
import bench_tasks as T
R=H+'/handoff_2026-11-25_mech/results'
specs=[s.split(':') for s in sys.argv[2:]]
nc=min(len(specs),5); nr=(len(specs)+nc-1)//nc
fig,axs=plt.subplots(nr,nc,figsize=(4.4*nc,4.6*nr),squeeze=False)
for ax,(lab,dr,seed) in zip(axs.ravel(),specs):
    seed=int(seed); t=T.TASKS['GripperCubeLift'](seed); m=t.model; nq=m.nq; d=mujoco.MjData(m)
    ob=m.body('cubeA').id; ids=[m.geom(n).id for n in ('pad0','padr0')]
    a=T._qpos_adr(m,'cubeA'); c0=t.x_0[a:a+3]; w=T._qpos_adr(m,'wx')
    recs=[r for r in pickle.load(open(f'{R}/{dr}/{lab}_{seed}.pkl','rb')) if r['kind']=='ip']
    first=[]
    for r in recs:
        if first and int(r['it'])<=int(first[-1]['it']): break
        first.append(r)
    cm=plt.get_cmap('viridis')
    def pads(x):
        d.qpos[:]=x[:nq]; mujoco.mj_kinematics(m,d)
        Rc=d.xmat[ob].reshape(3,3); pc=d.xpos[ob]
        return [1e3*(d.geom_xpos[g]-c0) for g in ids], 1e3*(pc-c0), np.arctan2(Rc[1,0],Rc[0,0])
    def cube(pc,yaw,**kw):
        cs=np.array([[-25,-25],[25,-25],[25,25],[-25,25],[-25,-25]]); Rz=np.array([[np.cos(yaw),-np.sin(yaw)],[np.sin(yaw),np.cos(yaw)]])
        p=cs@Rz.T+pc[:2]; ax.plot(p[:,0],p[:,1],**kw)
    q=t.x_0[a+3:a+7]; y0=2*np.arctan2(q[3],q[0]); cube(np.zeros(3),y0,color='k',lw=1.5)
    for i,r in enumerate(first):
        X=np.asarray(r['X']); (pl,pr),pc,yaw=pads(X[-1]); col=cm(i/max(len(first)-1,1))
        for p_ in (pl,pr): ax.add_patch(plt.Circle((p_[0],p_[1]),6,fc=col,ec='k',lw=0.3,alpha=0.8,zorder=3))
        ax.plot([pl[0],pr[0]],[pl[1],pr[1]],'-',color=col,lw=0.6,alpha=0.6)
    X=np.asarray(first[-1]['X']); tr=[pads(x) for x in X]
    PL=np.array([p[0][0] for p in tr]); PRr=np.array([p[0][1] for p in tr])
    ax.plot(PL[:,0],PL[:,1],'r.-',lw=0.8,ms=2); ax.plot(PRr[:,0],PRr[:,1],'b.-',lw=0.8,ms=2)
    cube(tr[-1][1],tr[-1][2],color='m',lw=1,ls='--')
    wz=1e3*X[:,w+2]
    ax.set_aspect('equal'); ax.set_xlim(-150,90); ax.set_ylim(-150,90); ax.grid(alpha=0.3)
    ax.set_title(f'{lab} s{seed} yaw {np.degrees(y0):.0f} its {int(first[-1]["it"])} st {first[-1].get("status")} r {float(first[-1]["r"]):.2f}\nwz end {wz[-1]:.0f} min {wz.min():.0f} padz-lo end {PL[-1,2]+1e3*c0[2]:.0f}',fontsize=8)
fig.tight_layout(); fig.savefig(sys.argv[1],dpi=80); print('wrote',sys.argv[1])
