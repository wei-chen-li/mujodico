import sys, os, json
os.environ['JAX_PLATFORMS']='cpu'
H='mujodico/docs'
for d in ('handoff_2026-11-23_bench/scripts','handoff_2026-11-24_pace/scripts','handoff_2026-11-22/scripts','handoff_2026-11-14/followup/scripts','handoff_2026-11-25_mech/scripts'):
    sys.path.insert(0, os.path.join(H,d))
import numpy as np
import bench_tasks as T
sf=json.load(open(os.path.dirname(__file__)+'/solvefrac.json'))
out=[]
for s in range(40):
    t=T.TASKS['GripperCubeLift'](s); m=t.model
    a=T._qpos_adr(m,'cubeA'); b=T._qpos_adr(m,'cubeB')
    pa=t.x_0[a:a+3]; q=t.x_0[a+3:a+7]; ya=2*np.arctan2(q[3],q[0])
    pb=t.x_0[b:b+3]
    az=np.arctan2(pa[1],pa[0])   # direction wrist->cube
    # approach direction in cube frame: angle of (wrist - cube) relative to cube axes
    rel=np.degrees(np.arctan2(-pa[1],-pa[0])-ya)  # where wrist sits in cube frame
    relm=(rel+45)%90-45   # deviation from nearest face normal (0=face-on, +-45 = corner-on)
    # which face: 
    k,n=sf[str(s)]
    out.append((s,pa[0],pa[1],np.degrees(ya),np.degrees(az),rel%360,relm,k,n))
    print(f's{s:2d} cube x {1e3*pa[0]:5.1f} y {1e3*pa[1]:5.1f} yaw {np.degrees(ya):6.1f} | wrist->cube az {np.degrees(az):5.1f} dist {1e3*np.hypot(pa[0],pa[1]):5.1f} | wrist in cube frame {rel%360:6.1f} dev-from-face {relm:6.1f} | solved {k}/{n}')
o=np.array(out)
fr=o[:,7]/o[:,8]
for i,nm in ((1,'x'),(2,'y'),(3,'yaw'),(4,'az'),(6,'dev'),):
    print(nm,'corr with solve frac', np.corrcoef(o[:,i],fr)[0,1].round(2), ' |.| corr', np.corrcoef(np.abs(o[:,i]),fr)[0,1].round(2))
np.save(os.path.dirname(__file__)+'/feat.npy',o)
