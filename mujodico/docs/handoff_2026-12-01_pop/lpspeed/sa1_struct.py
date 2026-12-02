import sys, os, pickle, numpy as np, scipy.sparse as sp
A='/storage/ice1/5/3/gchou3/mujodico-dev/mujodico_transfer_2026-11-24/mujodico-main-dev/mujodico/docs/handoff_2026-12-01_pop/scripts/auto'
sys.path[:0]=[A, os.path.join(os.path.dirname(A),'geo')]
os.environ.setdefault('JAX_PLATFORMS','cpu')
import lp as L, scipy.optimize as so
from scene import Scene, load_task
from kin import Kin
nm,_,sd=sys.argv[1].partition(':'); Kreg=int(sys.argv[2])
S=Scene(load_task(nm,int(sd or 0))); K=Kin(S,3000); B=L.build(S,K,Kreg=Kreg)
got={}
class R: x=None; status=1; message='cap'; fun=0
def fake(c,A_ub=None,b_ub=None,A_eq=None,b_eq=None,bounds=None,**kw):
    got.update(c=c,Aub=A_ub,bub=b_ub,Aeq=A_eq,beq=b_eq,bounds=bounds,V=dict(sys._getframe(1).f_locals['V'])); return R()
so.linprog=fake; L._stage((B,len(B['rest'])-1))
V=got['V']; n=len(got['c']); grp=np.full(n,-1)   # -1 = global (a), else world index
worlds={}
for key,j in V.items():
    if key[0] in ('a','da'): continue
    w=key[2]; grp[j]=worlds.setdefault(w,len(worlds))
print('worlds',len(worlds),'global vars',(grp<0).sum(),'vars per world min/max',np.bincount(grp[grp>=0]).min(),np.bincount(grp[grp>=0]).max())
for nmM in ['Aub','Aeq']:
    M=sp.csr_matrix(got[nmM]); kinds={}
    for r in range(M.shape[0]):
        cols=M.indices[M.indptr[r]:M.indptr[r+1]]; ws=set(grp[cols][grp[cols]>=0].tolist()); hasg=(grp[cols]<0).any()
        kind=('glob-only' if not ws else 'local' if len(ws)==1 else f'link{min(len(ws),9)}')+('+a' if hasg and ws else '')
        kinds[kind]=kinds.get(kind,0)+1
    print(nmM,M.shape,kinds)
pickle.dump(dict(grp=grp,V=V,**{k:got[k] for k in ['c','Aub','bub','Aeq','beq','bounds']},B={k:B[k] for k in ['reach','rest','N','slots']}),open(f'{os.path.dirname(os.path.abspath(__file__))}/struct_{nm}_K{Kreg}.pkl','wb'))
