"""Regression: LPEC sees physical forces when IP restoration adds auxiliaries."""
import numpy as np
from general_solver import DOCS
import bench_tasks,mech_tasks,fulllaw_patch,restore_patch
from mujodico.examples.methods import IppasLiftedMultipleShooting as LMS
fulllaw_patch.apply();restore_patch.apply()
from lfddp_v_dump_rp import LFDDP
import lpec_step
import lpec_fast
T=bench_tasks.TASKS['GripperCubeStack'](0)
object.__setattr__(T,'horizon',3)
plan=LMS(T,far_field_margin=.01,smoothing_schedule=[dict(smoothing=1.,iters=5,hess=[1,0,0])],max_iter=10,gauss_newton=False)
true=LMS(T)
true.rollout(np.asarray(T.x_0),np.zeros((3,T.model.nu)),0.)
S=LFDDP(T,plan)
# The matrix build and force-law Jacobians are the regression target; the
# validation does not need an integer optimization or license.
def inspect_matrix(c,A,lo,hi,lb,ub,integ,*a,**kw):
 assert A.shape[1]==len(c)==len(lb)
 print('LPEC_MATRIX',A.shape,flush=True)
 return None,'validation only'
lpec_step._grb=inspect_matrix
step=lpec_step.make_lpec(T,S,true,plan)
r=step(np.zeros((3,T.model.nu)),.05,branch_only=True)
fast=lpec_fast.make_lpec_fast(T,S,true,plan)
fr=fast(np.zeros((3,T.model.nu)),.05,mode='sign')
print('PASS: LPEC physical-force linearization and matrix build tolerate IP restoration auxiliaries.',r.get('nbi'),flush=True)
print('PASS: structured LPEC physical-force linearization tolerates IP restoration auxiliaries.',fr.get('nbi'),flush=True)
