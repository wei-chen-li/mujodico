import sys, os, time, numpy as np
A=os.path.join(os.path.dirname(os.path.abspath(__file__)),'..','scripts','auto'); sys.path[:0]=[A, os.path.join(os.path.dirname(A),'geo')]
import lp as L, lp_ipm as LI, jax
from scene import Scene, load_task
from kin import Kin
seeds=list(range(50,60)); Bs=[]
for sd in seeds:
    S=Scene(load_task('GripperCubeLift',sd)); K=Kin(S,3000); Bs.append(L.build(S,K,Kreg=12))
keys=[LI.struct_key(B) for B in Bs]; print('keys',[k[-6:] for k in keys])
B0=Bs[0]; B1=next(B for B,k in zip(Bs,keys) if k!=keys[0]) if len(set(keys))>1 else None
if B1 is not None:
    for f in ['mu','mg','grav']: print(f, np.max(np.abs(np.asarray(B0[f])-np.asarray(B1[f]))))
    print('patch c diff',max(np.abs(p['c']-q['c']).max() for p,q in zip(B0['patches'],B1['patches'])), 'n diff',max(np.abs(p['n']-q['n']).max() for p,q in zip(B0['patches'],B1['patches'])))
    print('excl equal',B0['excl']==B1['excl'],'nsup',len(B0['support']['points']),len(B1['support']['points']))
rs=LI.solve_many(Bs,verbose=True)
for sd,r in zip(seeds,rs): print(sd,'ok',r['ipm_ok'],'err max',np.round(r['err'].max(0),5),'iters',r['iters'].tolist())
print('jax cache dir',jax.config.jax_compilation_cache_dir, 'files', len(os.listdir(jax.config.jax_compilation_cache_dir)) if jax.config.jax_compilation_cache_dir else None)
