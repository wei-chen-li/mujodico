import os, sys
os.environ['IPPAS_EXPORT'] = ''; os.environ['SLACK_W'] = '1e-3'; os.environ['SLACK_F'] = '3'
R = '/storage/ice1/5/3/gchou3/mujodico-dev/mujodico_transfer_2026-11-24/mujodico-main-dev/mujodico/docs'
sys.path.insert(0, R + '/handoff_2026-11-25_mech/scripts')
import numpy as np, jax.numpy as jp
import mechlib as M
sys.path.insert(0, R + '/handoff_2026-11-28_r3/scripts'); import slack_patch
from mujodico.examples.methods import transcription_lifted_multiple_shooting as tl
from simtools import sim_true
T = M.T
for task, lab, plans, s in [('AllegroBarLift', 'ABSR', R + '/handoff_2026-11-28_fixes/results/gpu/plans', 4), ('GripperCubeStack', None, None, 0)]:
  t = T.TASKS[task](s); m = t.model
  base = tl.LiftedMultipleShootingTranscription(t)
  st_base = base.stage_cost
  slack_patch.apply()
  pt = tl.LiftedMultipleShootingTranscription(t)
  if lab:
    us = np.load(f'{plans}/{lab}_{task}_{s}.npz')['us']
  else:
    us = np.zeros((t.horizon, m.nu)); us[:, 2] = -0.08   # wrist target 8 cm below start: pressed onto the table / cube
  X = sim_true(t, us)
  for k in (0, 30, 50):
    k = min(k, len(us) - 1)
    w = np.zeros(pt.params.u_ref.shape[0] if False else 1)
    wv = jp.concatenate([jp.asarray(us[k]), jp.zeros(10000)])[:len(us[k]) + 0]
    d = float(pt.stage_cost(jp.asarray(X[k]), jp.asarray(us[k]), pt.params) - st_base(jp.asarray(X[k]), jp.asarray(us[k]), base.params))
    off = t.u_offset
    F = m.actuator_gainprm[:3, 0] * (us[k, :3] + off[:3] - X[k, [m.jnt_qposadr[m.actuator_trnid[i, 0]] for i in range(3)]]) + m.actuator_biasprm[:3, 2] * X[k, [m.nq + m.jnt_dofadr[m.actuator_trnid[i, 0]] for i in range(3)]]
    ref = 1e-3 * np.sum(np.maximum(np.abs(F) - 3, 0) ** 2)
    print(f'{task} k {k}: patched - base = {d:.6f}  hand = {ref:.6f}  F = {F.round(2)}')
  tl.LiftedMultipleShootingTranscription._slack_patched = False
  tl.LiftedMultipleShootingTranscription.__init__ = tl.LiftedMultipleShootingTranscription.__init__.__wrapped__ if hasattr(tl.LiftedMultipleShootingTranscription.__init__, '__wrapped__') else tl.LiftedMultipleShootingTranscription.__init__
