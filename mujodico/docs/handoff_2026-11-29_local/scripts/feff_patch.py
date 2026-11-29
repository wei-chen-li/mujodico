"""Servo-force effort instead of posture effort (2026-11-29 local session, proposal 2; opt-in: FEFF=1).

Mechanism it targets: the task cost charges control POSTURE, R (u - u_ref)^2 with u = servo target relative to home.  That
makes (a) a static press into an obstacle free (the target hides a force, not a state change: Allegro servo dead zone,
heavy-stage plans pressing immovable objects, which then shove the true object at the stage switch), (b) terminal command
spikes nearly free (servo lag), and (c) a DOF held away from home (a closed thumb) cost R range^2 on EVERY step, so the far-field
attraction is paid by the cheap wrist (thumb acquisition ratio 0.015-0.08 vs 0.73).

Term: for the actuators in FEFF_ACT (default all joint-transmission position servos)
    posture part  ->  FEFF_POST * R_jj (u_j - u_ref_j)^2                       (kept small, default 0.1)
    force part    ->  FEFF_K * R_jj * e_j^2,   e_j = u_j + q0_j - q_j - (kv_j / kp_j) qdot_j  = F_j / kp_j
i.e. the same R, applied to the servo error (force / kp) instead of the target's offset from home.  A full-range static press
costs what a full-range posture cost before; free motion and holding a pose in free space cost (almost) nothing; a target
spike is charged at once.  Uses params.R, so exploration-only effort scaling (--effort-amin / -amax) still applies.  The
success metric / true-law judge are untouched.  Requires IPPAS_EXPORT=''."""
import os
import dataclasses
import numpy as np
import jax.numpy as jp


def apply():
  if os.environ.get('FEFF', '0') in ('', '0'):
    return
  from mujodico.examples.methods import transcription_lifted_multiple_shooting as tl
  cls = tl.LiftedMultipleShootingTranscription
  if getattr(cls, '_feff_patched', False):
    return
  assert os.environ.get('IPPAS_EXPORT', None) == '', 'feff_patch needs IPPAS_EXPORT=""'
  K = float(os.environ.get('FEFF_K', '1') or 1)
  POST = float(os.environ.get('FEFF_POST', '0.1'))
  act_env = os.environ.get('FEFF_ACT', 'all')
  init0 = cls.__init__

  def __init__(self, task, *a, **k):
    init0(self, task, *a, **k)
    m = task.model
    acts = [i for i in range(m.nu) if int(m.actuator_trntype[i]) == 0] if act_env == 'all' else \
        [int(v) for v in act_env.split(',') if v.strip()]
    kp = np.array([float(m.actuator_gainprm[i, 0]) for i in acts])
    q0 = np.array([float(m.actuator_biasprm[i, 0]) / float(m.actuator_gainprm[i, 0]) for i in acts])
    kv = np.array([-float(m.actuator_biasprm[i, 2]) for i in acts])
    qa = np.array([int(m.jnt_qposadr[int(m.actuator_trnid[i, 0])]) for i in acts])
    va = np.array([m.nq + int(m.jnt_dofadr[int(m.actuator_trnid[i, 0])]) for i in acts])
    post = np.ones(task.nu); post[acts] = POST
    post_M = jp.asarray(np.sqrt(np.outer(post, post)))
    ai_, q0_, qa_, va_, kvr_ = (jp.asarray(acts, int), jp.asarray(q0), jp.asarray(qa, int), jp.asarray(va, int),
                                jp.asarray(kv / kp))
    st0 = self.stage_cost

    def stage_cost(x, w, params):
      e = w[ai_] + q0_ - x[qa_] - kvr_ * x[va_]
      Rd = jp.diag(params.R)[ai_]
      return st0(x, w, dataclasses.replace(params, R=params.R * post_M)) + K * jp.sum(Rd * e ** 2)

    self.stage_cost = stage_cost
    print(f'feff_patch: K {K} posture x{POST} on actuators {acts} (kp {kp.tolist()}, kv/kp {np.round(kv / kp, 4).tolist()})',
          flush=True)

  cls.__init__ = __init__
  cls._feff_patched = True
