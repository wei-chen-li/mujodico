"""Unit check of feff_patch against a hand computation (AllegroBarLift ABSR s4 plan, all actuators; FEFF_POST 0.1, K 1)."""
import os, sys
os.environ['IPPAS_EXPORT'] = ''; os.environ['FEFF'] = '1'; os.environ['JAX_PLATFORMS'] = 'cpu'
R = '/storage/ice1/5/3/gchou3/mujodico-dev/mujodico_transfer_2026-11-24/mujodico-main-dev/mujodico/docs'
sys.path.insert(0, R + '/handoff_2026-11-25_mech/scripts')
import numpy as np, jax.numpy as jp
import mechlib as M
sys.path.insert(0, R + '/handoff_2026-11-29_local/scripts'); import feff_patch
from mujodico.examples.methods import transcription_lifted_multiple_shooting as tl
from simtools import sim_true
T = M.T
t = T.TASKS['AllegroBarLift'](4); m = t.model
base = tl.LiftedMultipleShootingTranscription(t); st_base = base.stage_cost
feff_patch.apply(); pt = tl.LiftedMultipleShootingTranscription(t)
us = np.load(R + '/handoff_2026-11-28_fixes/results/gpu/plans/ABSR_AllegroBarLift_4.npz')['us']; X = sim_true(t, us)
Rd = np.diag(np.asarray(t.R)); acts = [i for i in range(m.nu) if m.actuator_trntype[i] == 0]
qa = [m.jnt_qposadr[m.actuator_trnid[i, 0]] for i in acts]; va = [m.nq + m.jnt_dofadr[m.actuator_trnid[i, 0]] for i in acts]
kp = m.actuator_gainprm[acts, 0]; kv = -m.actuator_biasprm[acts, 2]; q0 = m.actuator_biasprm[acts, 0] / kp
for k in (0, 30, 60):
  x, u = X[k], us[k]
  d = float(pt.stage_cost(jp.asarray(x), jp.asarray(u), pt.params) - st_base(jp.asarray(x), jp.asarray(u), base.params))
  e = u[acts] + q0 - x[qa] - kv / kp * x[va]
  post = np.sum(Rd * (u - np.asarray(t.u_ref)) ** 2)
  ref = np.sum(Rd[acts] * e ** 2) - 0.9 * post
  print(f'k {k}: patched - base = {d:.6f}  hand = {ref:.6f}  (posture {post:.4f}, force part {np.sum(Rd[acts]*e**2):.4f})')
