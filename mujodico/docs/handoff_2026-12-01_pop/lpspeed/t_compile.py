"""cold-start cost of the block IPM: first solve (main settings), retry-settings solve, warm re-solve.
    python t_compile.py <module_dir> cube|bar [B]
Run with IPPAS_JAX_CACHE / LP_IPM_EXE_CACHE pointing at an empty dir for 'cold', the same dir again for 'disk-warm'."""
import sys, os, time, pickle
t00 = time.perf_counter()
mod_dir, task = sys.argv[1], sys.argv[2]; Bn = int(sys.argv[3]) if len(sys.argv) > 3 else 16
sys.path.insert(0, os.path.abspath(mod_dir))
import numpy as np
import block_ipm2 as BI
H = os.path.dirname(os.path.abspath(__file__))
D = pickle.load(open(os.path.join(H, 'cube_batch.pkl' if task == 'cube' else 'allegro_batch.pkl'), 'rb'))
S = pickle.load(open(os.path.join(H, 'struct_GripperCubeLift_K12.pkl' if task == 'cube' else 'struct_AllegroBBarLift20H_K12.pkl'), 'rb'))
L = BI.from_scipy(D['c'], D['Aub'], D['bub'], D['Aeq'], D['beq'], S['grp'])
import jax; jax.block_until_ready(L.d['c'])
t_setup = time.perf_counter() - t00
idx = np.arange(Bn) % D['LB'].shape[0]
LB, UB = D['LB'][idx], D['UB'][idx]
main = dict(tol=1e-4, n_gondzio=2, reg_p=1e-8, reg_d=1e-6, max_it=80, chunk=0)
retry = dict(tol=1e-5, n_gondzio=0, reg_p=1e-7, reg_d=1e-5, max_it=120, chunk=0)
def T(**kw):
    t = time.perf_counter(); X, info = L.solve(LB, UB, **kw); return time.perf_counter() - t, info
t1, i1 = T(**main); t2, i2 = T(**retry); t3, i3 = T(**main)
err = np.abs(i1['obj'] - D['objref'][idx]) / (1 + np.abs(D['objref'][idx]))
print(f'{task} B{Bn} {os.path.basename(os.path.normpath(mod_dir))}: setup+import {t_setup:.1f}s | first solve {t1:.1f}s | '
      f'retry-settings solve {t2:.1f}s | warm solve {t3:.2f}s | iters {i1["iters"].max()}/{i2["iters"].max()} '
      f'| max obj rel err {err.max():.1e} | total {time.perf_counter() - t00:.1f}s', flush=True)
