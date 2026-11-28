"""Zero-control model equilibrium diagnostic; no optimization or witness use."""
import json,sys
import numpy as np
import jax
import jax.numpy as jp
from general_solver import DOCS
import bench_tasks,mech_tasks,fulllaw_patch,model_law
from mujodico import trajopt
from mujodico.examples.methods import util
fulllaw_patch.apply()
t=bench_tasks.TASKS['GripperCapsuleCarry'](0)
model_law.setup(t,mode=sys.argv[1] if len(sys.argv)>1 else 'both',blur=True)
eps=t.contact_smoothing*.01
f,h,_,bounds=trajopt.lifted_shooting_transcription(mjmodel=t.model,contact_approximation=t.contact_approx,contact_smoothing=eps,u_bounds=t.u_bounds,far_field_margin=.01,lookahead_ref=eps)
nu=t.model.nu;nc=len(bounds[0])-nu
@jax.jit
def rollout(alpha):
 def one(x,_):
  def go():
   u=jp.zeros(nu);cf=-h(x,jp.r_[u,jp.zeros(nc)],None,jp.asarray(eps))
   return f(x,jp.r_[u,cf])
  xn=model_law.call(go,alpha)
  return xn,xn
 _,tail=jax.lax.scan(one,jp.asarray(t.x_0),None,length=t.horizon)
 return jp.r_[jp.asarray(t.x_0)[None],tail]
for a in (0.,.5,1.):
 X=np.asarray(rollout(jp.asarray(a))); bodies={}
 for j in range(t.model.njnt):
  if t.model.jnt_type[j]!=0:continue
  q=int(t.model.jnt_qposadr[j]);v=t.model.nq+int(t.model.jnt_dofadr[j])
  bodies[t.model.joint(j).name]=dict(end_delta=(X[-1,q:q+3]-X[0,q:q+3]).tolist(),max_height=float(np.max(X[:,q+2]-X[0,q+2])),max_speed=float(np.max(np.linalg.norm(X[:,v:v+3],axis=1))))
 metric=float(util.state_cost(np.asarray(t.metric_Q),np.asarray(t.x_goal),X[-1],t.quaternion_w_idxs))
 print(json.dumps(dict(alpha=a,metric=metric,bodies=bodies)),flush=True)
