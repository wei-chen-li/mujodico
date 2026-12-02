import sys, os, pickle, time, numpy as np
sys.path.insert(0,'/storage/ice1/5/3/gchou3/mujodico-dev/mujodico_transfer_2026-11-24/mujodico-main-dev/mujodico/docs/handoff_2026-12-01_pop/scripts/auto')
import pdlp_batch as PB
D=pickle.load(open(sys.argv[1],'rb')); method=sys.argv[2]; dtype=sys.argv[3]; maxit=int(sys.argv[4]); stages=[int(s) for s in sys.argv[5].split(',')]
ref=dict(zip([0,2,3,4,5],[0,0,1.491,0.7034,0.7003]))
L=PB.from_scipy(D['c'],D['Aub'],D['bub'],D['Aeq'],D['beq'],dtype=dtype)
X,info=L.solve(D['LB'][stages],D['UB'][stages],method=method,tol=1e-4,max_iter=maxit,verbose=int(os.environ.get('VB','40')))
print(method,dtype,'iters',info['iters'],'wall',round(info['wall'],1),'done',info['done'],'kkt',info['kkt'],'obj',np.round(info['obj'],4),'ref',[ref.get(s) for s in stages])
print('parts p/d/g', np.round(info['parts'],6))
