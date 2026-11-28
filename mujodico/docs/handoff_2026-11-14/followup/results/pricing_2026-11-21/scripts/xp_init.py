"""xp.py with the initial guess taken from saved plans: INIT_DIR/<INIT_LABEL>_<Task>_<seed>.npz (xs, ws).
Package source untouched; the task's xs_init / us_init are overridden per instance."""
import os, sys, runpy
os.environ.setdefault('IPPAS_EXPORT', '')
import numpy as np
from mujodico.examples import benchmark_ippas as B
D, L = os.environ['INIT_DIR'], os.environ['INIT_LABEL']
_make, _cls = B.make_task, {}
def make_task(name, seed):
    t = _make(name, seed)
    z = np.load(f'{D}/{L}_{name}_{seed}.npz')
    base = type(t)
    if base not in _cls:
        _cls[base] = type(base.__name__, (base,), dict(
            xs_init=property(lambda self: self._ov[0]), us_init=property(lambda self: self._ov[1])))
    object.__setattr__(t, '__class__', _cls[base])
    object.__setattr__(t, '_ov', (np.asarray(z['xs']), np.asarray(z['ws'])[:, :t.nu]))
    return t
B.make_task = make_task
XP = '/storage/ice1/5/3/gchou3/mujodico-dev/mujodico_transfer_2026-11-24/mujodico-main-dev/mujodico/docs/handoff_2026-11-14/followup/scripts/xp.py'
sys.argv = [XP] + sys.argv[1:]
runpy.run_path(XP, run_name='__main__')
