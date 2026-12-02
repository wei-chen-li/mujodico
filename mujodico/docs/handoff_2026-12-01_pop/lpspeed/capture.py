import os, sys, time, pickle
os.environ.setdefault('JAX_PLATFORMS','cpu')
A='/storage/ice1/5/3/gchou3/mujodico-dev/mujodico_transfer_2026-11-24/mujodico-main-dev/mujodico/docs/handoff_2026-12-01_pop/scripts/auto'
sys.path.insert(0,A)
import numpy as np, lp as L, gpu_lp as GL
from scene import Scene, load_task
from kin import Kin
nm,_,sd=sys.argv[1].partition(':'); Kreg=int(sys.argv[2])
t=time.perf_counter(); S=Scene(load_task(nm,int(sd or 0))); K=Kin(S,3000); B=L.build(S,K,Kreg=Kreg); tb=time.perf_counter()-t
t=time.perf_counter(); caps=GL.capture([(lambda k=k: L._stage((B,k))[1]) for k in range(B['N'])]); tc=time.perf_counter()-t
c,Aub,bub,Aeq,beq,_,_=caps[0]
print(nm,sd,'K',Kreg,'slots',len(B['slots']),'regions',len(B['R']),'excl',len(B['excl']),'build',round(tb,1),'capture(15 stage builds)',round(tc,1))
print('n',len(c),'m_ub',Aub.shape[0],'m_eq',Aeq.shape[0],'nnz',Aub.nnz+Aeq.nnz)
LB=np.stack([cp[5] for cp in caps]); UB=np.stack([cp[6] for cp in caps])
keys=[(LB[k].tobytes(),UB[k].tobytes()) for k in range(len(caps))]
print('distinct stages',len(set(keys)),'rest',B['rest'],'reach min/max',B['reach'].min(),B['reach'].max())
pickle.dump(dict(c=c,Aub=Aub,bub=bub,Aeq=Aeq,beq=beq,LB=LB,UB=UB,B={k:B[k] for k in ['rest','reach','k_lift','N']}),open(f'/tmp/{os.environ["USER"]}/lpspeed/{nm}_{sd or 0}_K{Kreg}.pkl','wb'))
