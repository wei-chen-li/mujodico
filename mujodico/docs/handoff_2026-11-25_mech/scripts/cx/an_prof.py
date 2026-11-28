"""Per read-out iterate of the first exploration: plan metric, true metric, feasibility, geometry class, plan lift.  usage: prof.py label dir seed [every]"""
import sys, os, pickle, importlib.util
S_=os.path.dirname(os.path.abspath(__file__)); av=sys.argv; sys.argv=[av[0]]
spec=importlib.util.spec_from_file_location('blow', S_+'/an_feas.py'); blow=importlib.util.module_from_spec(spec); spec.loader.exec_module(blow)
import numpy as np, mujoco
T=blow.T
lab,dr,seed=av[1],av[2],int(av[3]); ev=int(av[4]) if len(av)>4 else 4
recs=[r for r in pickle.load(open(f'{blow.R}/{dr}/{lab}_{seed}.pkl','rb')) if r['kind']=='ip']
first=[]
for q in recs:
    if first and int(q['it'])<int(first[-1]['it']): break
    first.append(q)
t=T.TASKS['GripperCubeLift'](seed); m=t.model; d=mujoco.MjData(m); a=T._qpos_adr(m,'cubeA'); w=T._qpos_adr(m,'wx')
prev=None
for i,q in enumerate(first):
    tr=np.asarray(q['tr']); rs = prev is not None and int(tr[-1,0])<prev
    prev=int(tr[-1,0])
    if i%ev and not rs and i!=len(first)-1: continue
    X=np.asarray(q['X']); c=blow.cls(m,d,X)
    print(f"{'RESTART ' if rs else ''}it {int(q['it']):3d} p {float(q['p']):.3f} r {float(q['r']):.3f} mode {int(tr[-1,1])} infpr {tr[-5:,3].min():.0e} | {c[0]:>5s} opp {c[1]:5.2f} wz(at closest) {c[2]:3.0f} q {c[3]:2.0f},{c[4]:2.0f} | plan cube dz end {1e3*(X[-1,a+2]-t.x_0[a+2]):5.1f} max {1e3*(X[:,a+2].max()-t.x_0[a+2]):5.1f} wrist z end {1e3*X[-1,w+2]:4.0f} jaws end {1e3*X[-1,T._qpos_adr(m,'jl')]:3.0f},{1e3*X[-1,T._qpos_adr(m,'jr')]:3.0f}")
