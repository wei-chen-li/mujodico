import sys, os, time, numpy as np
A=os.path.join(os.path.dirname(os.path.abspath(__file__)),'..','scripts','auto'); sys.path[:0]=[A, os.path.join(os.path.dirname(A),'geo')]
import lp as L, lp_ipm as LI
from scene import Scene, load_task
from kin import Kin
nm=sys.argv[1]; seeds=[int(s) for s in sys.argv[2].split(',')]; Kreg=int(sys.argv[3]); highs=os.environ.get('HIGHS','1')=='1'
for i,sd in enumerate(seeds):
    S=Scene(load_task(nm,sd)); K=Kin(S,3000); B=L.build(S,K,Kreg=Kreg)
    if i==0: print('bounds mismatch stages:',LI.check_bounds(B),flush=True)
    r=LI.solve_decomposed_ipm(B,verbose=True)
    line=f'{nm}:{sd} IPM wall {r["wall"]:.1f}s (build {r["t_build"]:.1f} solve {r["t_solve"]:.1f}, {r["n_distinct"]} distinct) status {r["ipm_status"]} slack {np.round(r["slack"],3)}'
    if highs and i==0:
        t=time.perf_counter(); h=L.solve_decomposed(B, workers=8); th=time.perf_counter()-t
        da=np.abs(h['a']-r['a']).max(); agree=np.mean(h['a'].argmax(2)==r['a'].argmax(2))
        line+=f'\n   HiGHS 8 procs {th:.1f}s slack {np.round(h["slack"],3)}  max|a diff| {da:.2f}  per-slot top-region agreement {agree:.2f}'
    print(line,flush=True)
