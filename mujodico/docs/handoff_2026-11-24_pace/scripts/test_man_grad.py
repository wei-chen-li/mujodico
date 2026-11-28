import os, sys
os.environ.setdefault('JAX_PLATFORMS', 'cpu')
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import numpy as np, jax, jax.numpy as jp
import closure_ssqn as CS, closure as CL, trans as TR, bench_tasks as T
t = T.TASKS['GripperCubeLift'](0); C = CL.Closure(t)
man = TR.make_man_local(t, C, k=2)
S = CS.ClosureSSQN(t, C, man=man)
U = np.load('../results/inits/GripperCubeLift_pre_s0.npz')['us']
u = jp.asarray(U.ravel()); eps = jp.asarray(S.base * 1.0)
args = (eps, jp.asarray(0.02), jp.asarray(0.0), jp.asarray(0.0), jp.asarray(1.0))
(v, aux), g = S.vg(u, *args)
rng = np.random.default_rng(0)
for i in range(3):
  d = rng.normal(size=u.shape); d /= np.linalg.norm(d)
  for h in (1e-4, 1e-5):
    vp = S.vg(u + h * d, *args)[0][0]; vm = S.vg(u - h * d, *args)[0][0]
    print(f'dir {i} h {h:g}: FD {(float(vp) - float(vm)) / (2 * h):.6g}  analytic {float(np.dot(np.asarray(g), d)):.6g}  man {float(aux[2]):.4f}')
