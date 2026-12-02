import sys, os, time, numpy as np
A=os.path.join(os.path.dirname(os.path.abspath(__file__)),'..','scripts','auto'); sys.path[:0]=[A, os.path.join(os.path.dirname(A),'geo')]
import lp as L, lp_ipm as LI
from scene import Scene, load_task
from kin import Kin
nm=sys.argv[1]; seeds=[int(s) for s in sys.argv[2].split(',')]; mode=sys.argv[3]; Kreg=12
t=time.perf_counter(); Bs=[]
for sd in seeds:
    S=Scene(load_task(nm,sd)); K=Kin(S,3000); Bs.append(L.build(S,K,Kreg=Kreg))
print(f'{nm}: scene+kin+build for {len(seeds)} seeds {time.perf_counter()-t:.1f}s (not LP)',flush=True)
if mode=='check':
    print('bounds mismatch stages:',LI.check_bounds(Bs[0]),flush=True)
    t=time.perf_counter(); h=L.solve_decomposed(Bs[0],workers=8); th=time.perf_counter()-t
    r=LI.solve_decomposed_ipm(Bs[0],verbose=True)
    print(f'  seed {seeds[0]}: HiGHS(8 procs) {th:.1f}s  vs lp_ipm {r["wall"]:.2f}s; max|a diff| {np.abs(h["a"]-r["a"]).max():.3f}; slack HiGHS {h["slack"].sum():.3f} ipm {r["slack"].sum():.3f}; ipm_ok {r["ipm_ok"]}',flush=True)
elif mode=='seq':
    for sd,B in zip(seeds,Bs):
        r=LI.solve_decomposed_ipm(B,verbose=False)
        print(f'  seed {sd}: {r["wall"]:.2f}s (struct {r["struct_src"]}, {r["n_solved"]} new LPs of {r["n_distinct"]} distinct, solve {r["t_solve"]:.2f}s) ok {r["ipm_ok"]}',flush=True)
elif mode=='many':
    rs=LI.solve_many(Bs,verbose=True); print('  all ok',all(r['ipm_ok'] for r in rs),flush=True)
