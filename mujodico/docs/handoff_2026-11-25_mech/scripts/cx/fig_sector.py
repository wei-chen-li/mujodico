"""Solve fraction of every stored full-solver arm against the approach direction in the cube frame (phi)."""
import json, os, sys, numpy as np
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
S=os.path.dirname(os.path.abspath(__file__))
o=np.load(S+'/feat.npy'); sf=json.load(open(S+'/solvefrac.json'))
phi=o[:,5]; fr=np.array([sf[str(int(s))][0]/sf[str(int(s))][1] for s in o[:,0]]); n=np.array([sf[str(int(s))][1] for s in o[:,0]])
fig,ax=plt.subplots(figsize=(8.6,3.6))
for lo,hi,lab in ((180,213.7,'A  face-on\nboth pads reach the near face'),(213.7,241,'B  near vertex between the pads'),(241,256,'C')):
    ax.axvspan(lo,hi,color='#f1f1f1' if lab[0]!='B' else '#ffffff',zorder=0)
    ax.text((lo+hi)/2,1.13,lab,ha='center',va='bottom',fontsize=8.5,color='#444444')
for x in (213.7,241): ax.axvline(x,color='#bbbbbb',lw=1,zorder=1)
big=n>=10
ax.scatter(phi[big],fr[big],s=64,color='#257de0',edgecolor='white',linewidth=1.2,zorder=3,label='seeds 0-19 (11-12 arms each)')
ax.scatter(phi[~big],fr[~big],s=64,color='#f47230',marker='s',edgecolor='white',linewidth=1.2,zorder=3,label='seeds 20-39 (4 arms each)')
for s_,x,y in zip(o[:,0].astype(int),phi,fr):
    if s_ in (11,10,20,29,32,28,38,4,0): ax.annotate(f's{s_}',(x,y),textcoords='offset points',xytext=(5,5),fontsize=7.5,color='#444444')
ax.set_xlim(182,254); ax.set_ylim(-0.06,1.1); ax.set_yticks([0,0.5,1]); ax.set_yticklabels(['0','half','all'])
ax.set_xlabel('direction from the cube to the wrist start, in the cube frame (deg; 225 = straight at a vertical edge)',fontsize=9)
ax.set_ylabel('share of arms that solved the seed',fontsize=9)
for sp in ('top','right'): ax.spines[sp].set_visible(False)
ax.spines['left'].set_color('#999999'); ax.spines['bottom'].set_color('#999999'); ax.tick_params(colors='#555555',labelsize=8.5)
ax.grid(axis='y',color='#e6e6e6',lw=0.8,zorder=0)
ax.legend(loc='center left',bbox_to_anchor=(0.01,0.55),frameon=False,fontsize=8.5)
ax.set_title('Cube lift: the start geometry decides the outcome',fontsize=10.5,loc='left',pad=34,color='#222222')
fig.tight_layout(); fig.savefig(sys.argv[1],dpi=130); print('wrote',sys.argv[1])
