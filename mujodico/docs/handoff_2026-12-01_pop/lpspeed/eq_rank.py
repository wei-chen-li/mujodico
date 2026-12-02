import sys, pickle, numpy as np, scipy.linalg as sl
S=pickle.load(open(sys.argv[1],'rb')); A=S['Aeq'].toarray(); V=S['V']; grp=S['grp']
inv={j:k for k,j in V.items()}
def rowtype(r):
    cols=np.nonzero(A[r])[0]; kinds={inv[c][0] for c in cols}; ws=set(grp[cols][grp[cols]>=0].tolist())
    return f"{'+'.join(sorted(kinds))}|{'glob' if not ws else 'local' if len(ws)==1 else 'link'}"
from collections import Counter
types=[rowtype(r) for r in range(A.shape[0])]; print(Counter(types))
Q,R,piv=sl.qr(A.T,mode='economic',pivoting=True); d=np.abs(np.diag(R)); rank=int((d>1e-9*d[0]).sum())
print('rows',A.shape[0],'rank',rank,'dependent',A.shape[0]-rank)
dep=piv[rank:]; print('dependent row types',Counter(types[r] for r in dep))
