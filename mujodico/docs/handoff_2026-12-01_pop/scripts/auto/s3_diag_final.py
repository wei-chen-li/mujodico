import sys,os; sys.path[:0]=['mujodico/docs/handoff_2026-12-01_pop/scripts/auto','mujodico/docs/handoff_2026-12-01_pop/scripts/geo']
import numpy as np, xfer_tool
from scene import load_task
from simtools import sim_true, metric
for it in sys.argv[1:]:
    nm,s=it.split(':'); s=int(s); t=load_task(nm,s); us=np.load(f'mujodico/docs/handoff_2026-12-01_pop/results/auto/S3C_{nm}_{s}.npz')['us']
    X=np.asarray(sim_true(t,us)); x=X[-1]; Q=np.diag(t.Q); e=x-t.x_goal
    print(it, 'metric', round(metric(t,x),4), 'terms', np.round(Q*e*e,4).tolist(), 'x', np.round(x[:5],3).tolist(), flush=True)
    for k in range(len(X)-12, len(X), 2): print('   ', k, np.round(X[k][2:5],3).tolist(), np.round(X[k][:2],3).tolist(), np.round(us[min(k,len(us)-1)],2).tolist())
