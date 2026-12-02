"""pure run time (same settings, compiled, 5 reps) of solve() at B16."""
import sys, os, time, pickle; sys.path.insert(0, os.path.abspath(sys.argv[1])); task = sys.argv[2]
import numpy as np, block_ipm2 as BI
H = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..')
D = pickle.load(open(os.path.join(H, 'cube_batch.pkl' if task == 'cube' else 'allegro_batch.pkl'), 'rb'))
S = pickle.load(open(os.path.join(H, 'struct_GripperCubeLift_K12.pkl' if task == 'cube' else 'struct_AllegroBBarLift20H_K12.pkl'), 'rb'))
L = BI.from_scipy(D['c'], D['Aub'], D['bub'], D['Aeq'], D['beq'], S['grp']); idx = np.arange(16) % D['LB'].shape[0]
kw = dict(tol=1e-4, n_gondzio=2, reg_p=1e-8, reg_d=1e-6, max_it=80, chunk=0)
L.solve(D['LB'][idx], D['UB'][idx], **kw); ts = []
for _ in range(5): t = time.perf_counter(); L.solve(D['LB'][idx], D['UB'][idx], **kw); ts.append(time.perf_counter() - t)
print(task, os.path.basename(os.path.normpath(sys.argv[1])), 'run times', ' '.join(f'{t:.2f}' for t in ts), flush=True)
