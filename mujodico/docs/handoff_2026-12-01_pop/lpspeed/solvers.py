import sys, time, pickle, numpy as np, os
from scipy.optimize import linprog
D=pickle.load(open(sys.argv[1],'rb')); c,Aub,bub,Aeq,beq,LB,UB=[D[k] for k in 'c Aub bub Aeq beq LB UB'.split()]
keys={}; 
for k in range(len(LB)): keys.setdefault((LB[k].tobytes(),UB[k].tobytes()),k)
ks=sorted(keys.values()); print('distinct stage reps',ks)
which=sys.argv[2].split(',')
for meth in which:
  tt=[];objs=[]
  for k in ks:
    t=time.perf_counter()
    if meth.startswith('grb'):
      import gurobipy as gp, scipy.sparse as sp
      m=gp.Model(); m.Params.OutputFlag=0; m.Params.Threads=int(os.environ.get("GT","1")); m.Params.Method={'grbp':0,'grbd':1,'grbb':2,'grbbx':2,'grbc':3}[meth]
      if meth=='grbbx': m.Params.Crossover=0
      x=m.addMVar(len(c),lb=LB[k],ub=UB[k]); m.setObjective(c@x); m.addConstr(Aub@x<=bub); m.addConstr(Aeq@x==beq); m.optimize(); o=m.ObjVal
    else:
      r=linprog(c,A_ub=Aub,b_ub=bub,A_eq=Aeq,b_eq=beq,bounds=np.c_[LB[k],UB[k]],method=meth); o=r.fun
    tt.append(time.perf_counter()-t); objs.append(o)
  print(f'{meth:10s} total {sum(tt):6.2f} s  per stage {np.round(tt,2)}  obj {np.round(objs,4)}',flush=True)
