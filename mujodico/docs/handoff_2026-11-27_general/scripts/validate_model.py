"""Check exact endpoints and law/application consistency of model continuation."""
import numpy as np
import jax
import jax.numpy as jp
from general_solver import DOCS
import bench_tasks,mech_tasks,fulllaw_patch
from mujodico import trajopt,mjx
import model_law
fulllaw_patch.apply()
t=bench_tasks.TASKS['GripperCubeLift'](0)
eps=t.contact_smoothing*.01
kw=dict(mjmodel=t.model,contact_approximation=t.contact_approx,contact_smoothing=eps,
        u_bounds=t.u_bounds,far_field_margin=.01,lookahead_ref=eps)
f,h,_,bounds=trajopt.lifted_shooting_transcription(**kw)
nu=t.model.nu;nc=len(bounds[0])-nu
x=jp.asarray(t.x_0);u=jp.zeros(nu)
def step(f,h,x,u):
    c=-h(x,jp.r_[u,jp.zeros(nc)],None,jp.asarray(eps))
    return f(x,jp.r_[u,c]),c
reference=jax.jit(lambda x,u:step(f,h,x,u))(x,u)
model_law.setup(t,mode='both',blur=True)
ff,hh,_,_=trajopt.lifted_shooting_transcription(**kw)
def continued(x,u,alpha):
    out=model_law.call(lambda:step(ff,hh,x,u),alpha)
    exact=model_law.call(ff.true_step,alpha,x,u,jp.asarray(eps))
    return out,exact
run=jax.jit(continued)
for alpha in (0.,.5,1.):
    out,exact=run(x,u,jp.asarray(alpha))
    np.testing.assert_allclose(out[0],exact[0],atol=1e-9,rtol=1e-9)
    np.testing.assert_allclose(out[1],exact[1],atol=1e-9,rtol=1e-9)
    if alpha==1.:
        np.testing.assert_allclose(out[0],reference[0],atol=1e-10,rtol=1e-10)
        np.testing.assert_allclose(out[1],reference[1],atol=1e-10,rtol=1e-10)
    print('MODEL_CHECK',alpha,'consistent',flush=True)
print('PASS: model continuation matches its force law at 0/0.5/1, and recovers the original endpoint.',flush=True)
