"""distinct stage LPs across seeds of one task -> one batch file with Gurobi barrier reference solutions"""
import sys, glob, pickle, time, numpy as np, gurobipy as gp
out=sys.argv[1]; files=sys.argv[2:]
D0=pickle.load(open(files[0],'rb')); c,Aub,bub,Aeq,beq=[D0[k] for k in 'c Aub bub Aeq beq'.split()]
LB=[];UB=[];seen={};src=[]
for f in files:
    D=pickle.load(open(f,'rb'))
    for k in range(len(D['LB'])):
        key=D['LB'][k].tobytes()+D['UB'][k].tobytes()
        if key not in seen: seen[key]=len(LB); LB.append(D['LB'][k]); UB.append(D['UB'][k]); src.append((f,k))
LB=np.array(LB); UB=np.array(UB); X=[]; obj=[]; tt=[]
for s in range(len(LB)):
    m=gp.Model(); m.Params.OutputFlag=0; m.Params.Threads=2; m.Params.Method=2; m.Params.Crossover=0
    x=m.addMVar(len(c),lb=LB[s],ub=UB[s]); m.setObjective(c@x); m.addConstr(Aub@x<=bub); m.addConstr(Aeq@x==beq)
    t=time.perf_counter(); m.optimize(); tt.append(time.perf_counter()-t); X.append(x.X); obj.append(m.ObjVal)
    print(s,src[s],round(tt[-1],2),round(obj[-1],5),flush=True)
pickle.dump(dict(c=c,Aub=Aub,bub=bub,Aeq=Aeq,beq=beq,LB=LB,UB=UB,Xref=np.array(X),objref=np.array(obj),tref=np.array(tt),src=src),open(out,'wb'))
