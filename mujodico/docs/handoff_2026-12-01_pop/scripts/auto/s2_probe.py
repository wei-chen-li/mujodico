"""S2 probe: serial sim_true (CPU) vs vmapped true-law rollouts (CPU / GPU). python s2_probe.py TASK SEED NPZ [B]"""
import os, sys, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import plan  # noqa
import xfer_tool  # noqa
import tgate_patch, truestep_patch; tgate_patch.enable(0.5e-3, 'true'); truestep_patch.enable()
import jax, jax.numpy as jp
from simtools import sim_true, metric, _TRUE
from scene import load_task
nm, seed, f = sys.argv[1], int(sys.argv[2]), sys.argv[3]; B = int(sys.argv[4]) if len(sys.argv) > 4 else 8
task = load_task(nm, seed); us = np.load(f)['us']; print(nm, 'H', task.horizon, 'nu', us.shape, 'nq', task.model.nq, 'nv', task.model.nv, 'devices', jax.devices(), flush=True)
t = time.time(); X = sim_true(task, us); print('serial first (compile)', round(time.time() - t, 2), flush=True)
t = time.time(); X = sim_true(task, us); ts = time.time() - t; print('serial', round(ts, 2), 'final', metric(task, X[-1]), flush=True)
tm = list(_TRUE.values())[0]; trans = tm.transcription; full = trans.true_step
rng = np.random.default_rng(0); UB = np.stack([us] + [us + 0.01 * rng.standard_normal(us.shape) * (i > 0) for i in range(1, B)])
lb, ub = task.u_bounds; UB = np.clip(UB, lb, ub)
def f1(x0_, us_):
    def step(x, u): xn, _ = full(x, u, jp.asarray(0.0)); return xn, xn
    _, xs = jax.lax.scan(step, x0_, us_); return jp.concatenate([x0_[None], xs])
x0 = np.asarray(task.x_0, np.float64)
for dev in jax.devices('cpu')[:1] + [d for d in jax.devices() if d.platform == 'gpu'][:1]:
    with jax.default_device(dev):
        g = jax.jit(jax.vmap(f1, in_axes=(None, 0)))
        t = time.time(); XB = np.asarray(g(jp.asarray(x0), jp.asarray(UB))); tc = time.time() - t
        t = time.time(); XB = np.asarray(g(jp.asarray(x0), jp.asarray(UB))); tb = time.time() - t
    ref = [X] + [sim_true(task, UB[i]) for i in range(1, min(B, 3))]
    d = [float(np.abs(XB[i, -1] - ref[i][-1]).max()) for i in range(len(ref))]
    print(dev.platform, 'B', B, 'compile+run', round(tc, 1), 'run', round(tb, 2), 'per-rollout', round(tb / B, 3), 'vs serial', round(ts, 2), 'max |dfinal|', d, 'finals', [metric(task, XB[i, -1]) for i in range(len(ref))], [metric(task, r[-1]) for r in ref], flush=True)
