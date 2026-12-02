import sys, pickle, numpy as np, gurobipy as gp
D=pickle.load(open(sys.argv[1],'rb')); k=int(sys.argv[2]); c,Aub,bub,Aeq,beq,LB,UB=[D[x] for x in 'c Aub bub Aeq beq LB UB'.split()]
m=gp.Model(); m.Params.Threads=2; m.Params.Method=2; m.Params.Crossover=0
x=m.addMVar(len(c),lb=LB[k],ub=UB[k]); m.setObjective(c@x); m.addConstr(Aub@x<=bub); m.addConstr(Aeq@x==beq); m.optimize()
