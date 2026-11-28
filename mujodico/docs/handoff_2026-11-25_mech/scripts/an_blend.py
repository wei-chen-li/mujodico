"""Push-basin check (2026-11-26): true-law cost along the straight control blend u(l) = (1 - l) u_plan + l u_witness between
a solver plan (push) and the scripted grasp witness.  Prints metric r(l) (task success metric) and the trajectory cost
J(l) = sum_k [x_k' Q x_k + (u_k - u_ref)' R (u_k - u_ref)] + x_N' Qf x_N (quaternion-aware, as util.state_cost), plus A's
final height / xy error.  usage: an_blend.py <Task> <plan.npz> <seed> [n=21]"""
import sys
import numpy as np
import mechlib as M
from simtools import sim_true, metric
import witnesses as W
from mujodico.examples.methods import util
T = M.T
name, pp, seed = sys.argv[1], sys.argv[2], int(sys.argv[3]); n = int(sys.argv[4]) if len(sys.argv) > 4 else 21
t = T.TASKS[name](seed); m = t.model; a = T._qpos_adr(m, 'cubeA')
up = np.asarray(np.load(pp)['us']); uw = np.asarray(W.WITNESS[name](t))
Q, Qf, R = (np.asarray(v) for v in (t.Q, t.Qf, t.R)); g = np.asarray(t.x_goal); ur = np.asarray(t.u_ref); qi = t.quaternion_w_idxs
def J(X, U):
  s = sum(util.state_cost(Q, g, x, qi) for x in X[:-1]) + util.state_cost(Qf, g, X[-1], qi)
  return float(s + np.einsum('ki,ij,kj->', U - ur, R, U - ur))
print(f'{name} s{seed}: plan {pp.split("/")[-1]}')
print('  l     r(l)     J(l)   A dz(mm)  A xy err(mm)')
for l in np.linspace(0, 1, n):
  U = (1 - l) * up + l * uw; X = sim_true(t, U)
  print(f'{l:5.2f} {metric(t, X[-1]):8.4f} {J(X, U):9.2f} {1e3 * (X[-1, a + 2] - t.x_0[a + 2]):8.1f} {1e3 * np.linalg.norm(X[-1, a:a + 2] - g[a:a + 2]):8.1f}')
