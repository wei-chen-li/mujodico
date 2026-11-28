"""Test 3 wrapper around xp.py: running (stage) joint-margin cost
RUN_MARGIN_W * sum(((q - center) / half_range)^8) over limited actuated joints.
Patches the transcription in-process (package source untouched); the export
cache is disabled because its key does not see the patch."""
import os, sys, runpy
os.environ['IPPAS_EXPORT'] = ''
import numpy as np, jax.numpy as jp
from mujodico.examples import methods
W = float(os.environ.get('RUN_MARGIN_W', '0'))
T = methods.LiftedMultipleShootingTranscription
_init = T.__init__
def __init__(self, task, *a, **k):
    _init(self, task, *a, **k)
    m = task.model
    jids = [int(m.actuator_trnid[i, 0]) for i in range(m.nu)
            if m.actuator_trntype[i] == 0 and m.jnt_limited[m.actuator_trnid[i, 0]]]
    idx = jp.asarray([int(m.jnt_qposadr[j]) for j in jids], dtype=int)
    c = jp.asarray([float(m.jnt_range[j].mean()) for j in jids])
    h = jp.asarray([float(np.diff(m.jnt_range[j])[0] / 2) for j in jids])
    base = self.stage_cost
    def stage_cost(x, w, params):
        return base(x, w, params) + W * jp.sum(((x[idx] - c) / h) ** 8)
    if W > 0 and len(jids):
        self.stage_cost = stage_cost
        print(f'[xp_margin] running margin cost active: w={W}, joints={jids}, range centers={np.asarray(c)}, half={np.asarray(h)}', flush=True)
T.__init__ = __init__
XP = '/storage/ice1/5/3/gchou3/mujodico-dev/mujodico_transfer_2026-11-24/mujodico-main-dev/mujodico/docs/handoff_2026-11-14/followup/scripts/xp.py'
sys.argv = [XP] + sys.argv[1:]
runpy.run_path(XP, run_name='__main__')
