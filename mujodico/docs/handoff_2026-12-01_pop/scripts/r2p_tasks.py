"""Clock variants of the cube-lift tasks for the proximal polish (F3-iv). Import after bench_tasks, mech_tasks, diag_tasks.

<Task>Clk = <Task> with diag_tasks' passive clock joint (qpos = time exactly, no force acts on it; appended last, so every
other index is unchanged) and NO hold cost (HOLD_K = 0, hold_patch stays off). With PROX_US=<npz pattern with {seed}> set,
each instance carries u_prox = the seed's handed-off controls (H, nu), which prox_patch.py turns into a time-indexed
proximal term. The success metric (metric_Q) ignores the clock."""
import os
import numpy as np
import bench_tasks as T
import mech_tasks as MT
import diag_tasks as DT


def _set_prox(task, seed):
    pat = os.environ.get('PROX_US')
    if not pat or type(task) in T._COMPUTING:      # u_offset probe instance (cls(0)) needs no reference
        return
    f = pat.format(seed=seed)
    if not os.path.exists(f):   # probe instances (the driver builds seed 0 once): neutral reference, loudly
        print(f'r2p_tasks: no hand-off controls for seed {seed} ({f}); u_prox = u_ref', flush=True)
        us = np.tile(np.asarray(task.u_ref, float), (task.horizon, 1))
    else:
        us = np.asarray(np.load(f)['us'], float)
    assert us.shape == (task.horizon, task.model.nu), (us.shape, task.horizon, task.model.nu)
    object.__setattr__(task, 'u_prox', us)


def clocked(base, tag='Clk'):
    class _K(base):
        HOLD_K = 0

        def __init__(self, seed=0):
            DT._CLOCK[0] += 1
            try:
                super().__init__(seed)
            finally:
                DT._CLOCK[0] -= 1
            DT._set_clock(self)
            _set_prox(self, seed)
    _K.__name__ = _K.__qualname__ = base.__name__ + tag
    _K.__doc__ = f'{base.__name__} with a passive clock joint (no hold cost); u_prox from PROX_US (R2P proximal polish).'
    return T.register(_K)


for _b in (T.GripperCubeLift, T.GripperCubeLiftAligned, MT.GripperCubeLiftM03):
    globals()[_b.__name__ + 'Clk'] = clocked(_b)
