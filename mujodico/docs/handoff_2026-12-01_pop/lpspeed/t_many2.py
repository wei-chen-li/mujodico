import sys, os, time, numpy as np
A=os.path.join(os.path.dirname(os.path.abspath(__file__)),'..','scripts','auto'); sys.path[:0]=[A, os.path.join(os.path.dirname(A),'geo')]
import lp as L, lp_ipm as LI
from scene import Scene, load_task
from kin import Kin
def Bs(seeds): return [L.build(S,Kin(S,3000),Kreg=12) for S in [Scene(load_task('GripperCubeLift',s)) for s in seeds]]
for name,seeds in [('call 1 (seeds 60-69)',range(60,70)),('call 2 (seeds 70-79)',range(70,80)),('call 3 (seeds 80-89)',range(80,90))]:
    b=Bs(seeds); rs=LI.solve_many(b)
    r=rs[0]; print(f'{name}: total {r["wall_total"]:.2f}s = prep {r["t_prep"]:.2f}s + solve {r["t_solve"]:.2f}s, {r["n_solved"]} new LPs -> {r["wall_total"]/len(b):.2f}s/seed',flush=True)
