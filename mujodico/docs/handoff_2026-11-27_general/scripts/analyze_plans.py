"""Mechanisms measured on saved exact-law replays, never infeasible lifted states."""
from pathlib import Path
import json,sys
import numpy as np
from general_solver import DOCS
import mechlib as M
r=Path(__file__).resolve().parents[1]/'results'
folders=sys.argv[1:] or ['pilot_dynamics','model','held']
rows=[]
tasks={}
geometries={}
for folder in folders:
 for p in sorted((r/folder).glob('*.json')):
  row=json.loads(p.read_text());npz=p.with_suffix('.npz')
  if not npz.exists():continue
  key=(row['task'],row['seed'])
  if key not in tasks:
   tasks[key]=M.T.TASKS[row['task']](row['seed'])
   if row['task']=='AllegroBarLift':
    M._K.pop(type(tasks[key]).__name__,None)
    geometries[key]=M.setup(tasks[key])
  T=tasks[key];m=T.model
  X=np.load(npz)['xs'];rec=dict(task=row['task'],label=row['label'],seed=row['seed'],metric=row['true_goal'],solved=row['true_ok'])
  bodies={}
  for j in range(m.njnt):
   if m.jnt_type[j]!=0:continue
   q=int(m.jnt_qposadr[j]);v=m.nq+int(m.jnt_dofadr[j]);g=np.asarray(T.x_goal)[q:q+3]
   quat=X[:,q+3:q+7];quat=quat/np.linalg.norm(quat,axis=1,keepdims=True)
   target=np.asarray(T.x_goal)[q+3:q+7];target=target/np.linalg.norm(target)
   orient_error=float(np.degrees(2*np.arccos(np.clip(abs(quat[-1]@target),0.,1.))))
   orient_motion=float(np.max(np.degrees(2*np.arccos(np.clip(abs(quat@quat[0]),0.,1.)))))
   bodies[m.joint(j).name]=dict(max_lift_mm=float(1000*np.max(X[:,q+2]-X[0,q+2])),xy_travel_mm=float(1000*np.linalg.norm(X[-1,q:q+2]-X[0,q:q+2])),final_xy_error_mm=float(1000*np.linalg.norm(X[-1,q:q+2]-g[:2])),final_z_error_mm=float(1000*(X[-1,q+2]-g[2])),max_speed=float(np.max(np.linalg.norm(X[:,v:v+3],axis=1))),final_orientation_error_deg=orient_error,max_orientation_motion_deg=orient_motion)
  rec['bodies']=bodies
  if row['task']=='AllegroBarLift':
   M._K[type(T).__name__]=geometries[key]
   k=M.setup(T);dist,frame,pos=M.kin(T,X)
   thumb=[];other=[]
   for i,(ga,gb) in enumerate(k['geom']):
    tags=[]
    for geom in (ga,gb):
     body=int(m.geom_bodyid[geom]);joints=[]
     while body:
      start=int(m.body_jntadr[body]);n=int(m.body_jntnum[body])
      joints += [m.joint(j).name for j in range(start,start+n)] if start>=0 else []
      body=int(m.body_parentid[body])
     tags.extend(joints)
    if any(s.startswith('thj') for s in tags):thumb.append(i)
    elif any(s.startswith(('ffj','mfj','rfj')) for s in tags):other.append(i)
   rec['thumb_min_gap_mm']=float(1000*np.min(dist[:,thumb])) if thumb else None
   rec['opposed_near_contacts']=False
   for i in thumb:
    for j in other:
     opp=-np.sum(frame[:,i,0,:]*frame[:,j,0,:],axis=1)
     if np.any((dist[:,i]<.006)&(dist[:,j]<.006)&(opp>.3)):rec['opposed_near_contacts']=True
  rows.append(rec)
  print(json.dumps(rec),flush=True)
(r/'plan_analysis.jsonl').write_text(''.join(json.dumps(z)+'\n' for z in rows))
