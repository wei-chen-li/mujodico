"""Scientific diagnostic of the partial physical bar lift; no optimization."""
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from general_solver import DOCS
import bench_tasks, mech_tasks

root=Path(__file__).resolve().parents[1]
task=bench_tasks.TASKS['AllegroBarLift'](1)
data=np.load(root/'results/held/H_REACH_AllegroBarLift_1.npz')
x=data['xs'];m=task.model
q=int(next(m.jnt_qposadr[j] for j in range(m.njnt) if m.jnt_type[j]==0))
wrist=int(m.joint('wz').qposadr[0])
t=np.arange(len(x))*m.opt.timestep
diagnosis=next(r for r in json.loads((root/'results/grasp_diagnosis.json').read_text())
               if r['label']=='H_REACH' and r['seed']==1)
fig,(ax,angle_ax)=plt.subplots(2,1,figsize=(7,5.8),sharex=True,layout='constrained')
ax.plot(t,1000*(x[:,q+2]-x[0,q+2]),label='Bar height',lw=2.4)
ax.plot(t,1000*(x[:,wrist]-x[0,wrist]),label='Wrist height',lw=2)
ax.axhline(80,color='0.4',ls='--',label='Bar target')
ax.axvline(diagnosis['first_loaded_opposition_seconds'],color='0.4',ls=':',
           label='First loaded opposing contacts')
ax.set(ylabel='Height change (mm)',xlim=(0,t[-1]),
       title='Bounded contact reach: uncontrolled bar motion, seed 1')
quat=x[:,q+3:q+7];quat=quat/np.linalg.norm(quat,axis=1,keepdims=True)
goal=np.asarray(task.x_goal)[q+3:q+7];goal=goal/np.linalg.norm(goal)
error=np.degrees(2*np.arccos(np.clip(np.abs(quat@goal),0.,1.)))
angle_ax.plot(t,error,lw=2,label='Bar orientation error')
angle_ax.axhline(0,color='0.4',ls='--')
angle_ax.axvline(diagnosis['first_loaded_opposition_seconds'],color='0.4',ls=':')
angle_ax.set(xlabel='Time (s)',ylabel='Orientation error (deg)')
angle_ax.grid(alpha=.2)
ax.grid(alpha=.2);ax.legend(fontsize=9,loc='best')
fig.savefig(root/'results/partial_bar_grasp.png',dpi=200)
fig.savefig(root/'results/partial_bar_grasp.pdf')
