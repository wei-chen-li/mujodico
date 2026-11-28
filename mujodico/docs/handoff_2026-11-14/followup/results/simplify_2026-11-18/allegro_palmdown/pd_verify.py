import sys, copy, numpy as np, mujoco
sys.path.insert(0,'/storage/ice1/5/3/gchou3/mujodico-dev/mujodico_transfer_2026-11-24/mujodico-main-dev/mujodico/docs/handoff_2026-11-14/followup/scripts'); import hard_tasks
from mujodico.examples.benchmark_ippas import make_task
from mujodico.examples.methods import IppasLiftedMultipleShooting
SP='/tmp/claude-1000/-home-gchou-PycharmProjects-mujodico-main-dev-mujodico/cb549af0-a1b1-4f17-9707-58c359c2cafc/scratchpad'
t=make_task('AllegroBallTableLarge',0); import os as _os
_MASS=float(_os.environ.get('MASS','0.526')); _KP=float(_os.environ.get('KP','1'))
def _apply(m):
    b=m.body('object').id; s=_MASS/m.body_mass[b]; m.body_mass[b]*=s; m.body_inertia[b]*=s
    m.actuator_gainprm[:16,0]=_KP; m.actuator_biasprm[:16,1]=-_KP
_TAG=f"m{_MASS:g}_kp{_KP:g}"
m=copy.deepcopy(t.model); _apply(m); m.opt.gravity[:]=[0,0,9.81]
object.__setattr__(t,'model',m); object.__setattr__(t,'horizon',120)
mm=IppasLiftedMultipleShooting(t)
for F in sys.argv[1:]:
    z=np.load(f'{SP}/pd_synth_{_TAG}_{F}.npz'); x=t.x_0.copy(); x[:16]=z['q']; x[16:19]=z['c']; x[19:23]=[1,0,0,0]; x[m.nq:]=0
    xs,_=mm.rollout(x,np.tile(z['u'],(120,1)),0.0)
    dr=np.linalg.norm(xs[:,16:19]-x[16:19],axis=1); v=np.linalg.norm(xs[-1,m.nq+16:m.nq+19])
    ok=np.isfinite(xs).all()
    # CPU
    d=mujoco.MjData(m); d.qpos[:]=x[:m.nq]; d.ctrl[:]=z['u']
    for _ in range(120): mujoco.mj_step(m,d)
    print(f'{_TAG} FMIN {F}: MJX drift 0.5s {100*dr[10]:.2f} cm, 1s {100*dr[20]:.2f}, 3s {100*dr[-1]:.2f} cm, last-1s change {100*np.linalg.norm(xs[-1,16:19]-xs[-21,16:19]):.3f} cm, speed {v:.4f} | CPU 3s drift {100*np.linalg.norm(d.qpos[16:19]-x[16:19]):.2f} cm', flush=True)
    np.save(f'{SP}/pd_settled_{_TAG}_{F}.npy', xs[-1])
