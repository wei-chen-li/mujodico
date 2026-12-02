import sys, os, pickle, numpy as np
sys.path.insert(0,os.path.join(os.path.dirname(os.path.abspath(__file__)),'..','scripts','auto'))
import block_ipm as BI
D=pickle.load(open(sys.argv[1],'rb')); S=pickle.load(open(sys.argv[2],'rb'))
L=BI.from_scipy(D['c'],D['Aub'],D['bub'],D['Aeq'],D['beq'],S['grp'],dtype='float64')
sel=[2,3,5]
for rp,rd in [(1e-9,1e-9),(1e-8,1e-6),(1e-6,1e-6),(1e-6,1e-4)]:
  for mi in [1,2,5,80]:
    X,info=L.solve(D['LB'][sel],D['UB'][sel],tol=1e-6,max_it=mi,reg_p=rp,reg_d=rd)
    print(rp,rd,'max_it',mi,'obj',info['obj'],'err',info['err'].max(1),'its',info['iters'],flush=True)
