"""Which constraint rows are violated in blown-up first-exploration iterates?  Rebuilds the stage-1 planning transcription (ncore W 1)
and evaluates dynamics defects and lifted-consistency residuals of dumped iterates.  usage: resid.py <dir> <label> <seed> [its...]"""
import os, sys, pickle
os.environ.setdefault('JAX_PLATFORMS','cpu'); os.environ['IPPAS_EXPORT']=''
os.environ.update(ROUND_SPLIT='1', ROUND_MODE='ncore', ROUND_GJ='0', ROUND_G='1')
H='/storage/ice1/5/3/gchou3/mujodico-dev/mujodico_transfer_2026-11-24/mujodico-main-dev/mujodico/docs'
for d in ('handoff_2026-11-23_bench/scripts','handoff_2026-11-24_pace/scripts','handoff_2026-11-22/scripts','handoff_2026-11-14/followup/scripts','handoff_2026-11-25_mech/scripts'):
    sys.path.insert(0, os.path.join(H,d))
import numpy as np, jax, jax.numpy as jp
jax.config.update('jax_enable_x64', True)
import round_patch; round_patch.apply()
import bench_tasks as T, mech_tasks
from mujodico.examples.benchmark_ippas import make_task
from mujodico.examples.methods import IppasLiftedMultipleShooting
from mujodico.trajopt._src import transcriptions as trx
from reloc_lms import LMS_KW

specs=sys.argv[1:]
task = make_task('GripperCubeLift', 0)
PHip = dict(smoothing=1.0, iters=10, hess=[1.0,0,0], mu_init=1e-3, mu_min=1e-2)
lms = IppasLiftedMultipleShooting(task, smoothing_schedule=[PHip], max_iter=410, **LMS_KW)
tr = lms.transcription; m = task.model; nu = task.nu; nq, nv = m.nq, m.nv
ncf = tr.nw - nu; eps = jp.asarray(float(tr.contact_smoothing)*1.0)
f = jax.jit(jax.vmap(lambda x,w: tr.dynamics(x,w)))
law = jax.jit(jax.vmap(lambda x,u: -tr.stage_equality(x, jp.concatenate([u, jp.zeros(ncf)]), None, eps)))
jn=[m.joint(j).name for j in range(m.njnt)]
grp=[]
for j in range(m.njnt):
    t=int(m.jnt_type[j]); grp+= [jn[j]+'.pos']*3+[jn[j]+'.quat']*4 if t==0 else [jn[j]+'.q']
for j in range(m.njnt):
    t=int(m.jnt_type[j]); grp+= [jn[j]+'.linvel']*3+[jn[j]+'.angvel']*3 if t==0 else [jn[j]+'.v']
grp=np.array(grp)
import collections
tally=collections.Counter(); n=0
for spec in specs:
    dr,lab,rng=spec.split(':',2); a,b=(int(v) for v in rng.split(':'))
    for seed in range(a,b):
        p=f'{H}/handoff_2026-11-25_mech/results/{dr}/{lab}_{seed}.pkl'
        if not os.path.exists(p): continue
        recs=[r for r in pickle.load(open(p,'rb')) if r['kind']=='ip']
        first=[]
        for q in recs:
            if first and int(q['it'])<int(first[-1]['it']): break
            first.append(q)
        trc=np.asarray(first[-1]['tr']); i1=np.where(trc[:,1]==1)[0]
        if len(i1)==0: continue
        k=int(trc[i1[0],0])
        pre=[q for q in first if int(q['it'])<k]
        if not pre: continue
        q=pre[-1]
        task=make_task('GripperCubeLift',seed)   # same model for every seed; only x0 differs (not needed for defects)
        X=jp.asarray(q['X']); W=jp.asarray(q['W'])
        dfx=np.abs(np.asarray(f(X[:-1],W)-X[1:])); h=np.abs(np.asarray(W[:,nu:]-law(X[:-1],W[:,:nu])))
        by={g: dfx[:,grp==g].max() for g in sorted(set(grp))}
        top=sorted(by.items(), key=lambda kv:-kv[1])[:3]
        kd=int(np.argmax(dfx.max(1)))
        n+=1; tally[top[0][0]]+=1
        print(f"{lab} s{seed:2d}: restoration at it {k:3d}; last iterate before (it {int(q['it'])}): dyn defect max {dfx.max():.2e} at stage {kd}: "+', '.join(f'{g} {v:.1e}' for g,v in top)+f" | consistency max {h.max():.1e} | all defect L1 {dfx.sum():.1e}, of which cube angvel {dfx[:,grp=='cubeA.angvel'].sum():.1e}", flush=True)
print('== runs with restoration analysed:', n, '| largest dynamics defect is in:', dict(tally))
