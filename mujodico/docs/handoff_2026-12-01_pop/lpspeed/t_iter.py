import sys, os, pickle, time, numpy as np
sys.path.insert(0,os.path.join(os.path.dirname(os.path.abspath(__file__)),'..','scripts','auto'))
import pdlp_batch as PB, jax
print(jax.devices())
D=pickle.load(open(sys.argv[1],'rb'))
for backend in ['segment','bcsr']:
  for dtype in ['float32','float64']:
    L=PB.from_scipy(D['c'],D['Aub'],D['bub'],D['Aeq'],D['beq'],dtype=dtype,backend=backend)
    for Bn in [1,8,32,128]:
        idx=np.arange(Bn)%len(D['LB'])
        L.solve(D['LB'][idx],D['UB'][idx],tol=0,max_iter=128)   # compile
        X,info=L.solve(D['LB'][idx],D['UB'][idx],tol=0,max_iter=2048,chunk=256)
        print(f'{backend:8s} {dtype} B={Bn:4d}: {1e3*info["wall"]/2048:.3f} ms/iter  ({1e3*info["wall"]/2048/Bn:.4f} ms per LP-iter)',flush=True)
