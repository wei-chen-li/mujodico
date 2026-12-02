"""S4: replay saved controls under the honest judge; print per knot the passive bodies (sim vs plan dump).
usage: s4_trace.py Task:seed controls.npz plan_dump.npz"""
import os, sys; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import plan  # noqa
import xfer_tool  # noqa
from scipy.spatial.transform import Rotation as R
import tgate_patch, truestep_patch; tgate_patch.enable(0.5e-3, 'true'); truestep_patch.enable()
from simtools import sim_true, metric
from scene import Scene, load_task
from kin import Kin
import abstract_multi as AMU
nm, _, sd = sys.argv[1].partition(':'); seed = int(sd or 0); task = load_task(nm, seed); S = Scene(task)
MM = AMU.MultiModel(S, Kin(S, 300), nsamp=300); m = S.m
us = np.load(sys.argv[2])['us']; pl = np.load(sys.argv[3]); X = np.asarray(sim_true(task, us)); N = len(pl['X0']) - 1
print('final metric', float(metric(task, X[-1])))
for k in range(N + 1):
    t = int(round(k * (len(X) - 1) / N)); x = X[t]; line = [f'k {k:2d}']
    for bi, B_ in enumerate(MM.bodies):
        if B_['kind'] == 'free':
            a = B_['qadr']; p = x[a:a + 3]; Rr = R.from_quat(np.roll(x[a + 3:a + 7], -1)); rv = (Rr * R.from_matrix(B_['R0']).inv()).as_rotvec()
            pp = pl[f'X{bi}'][k]
            line.append(f"{B_['name']} p {np.round(1e3 * p).astype(int).tolist()} (plan {np.round(1e3 * pp[:3]).astype(int).tolist()}) rv {np.round(rv, 2).tolist()} (plan {np.round(pp[3:], 2).tolist()})")
        else:
            line.append(f"{B_['name']} {np.round(1e3 * x[B_['qa']], 1).tolist()} (plan {np.round(1e3 * pl[f'X{bi}'][k], 1).tolist()})")
    print(' | '.join(line), flush=True)
