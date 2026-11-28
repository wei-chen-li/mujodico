"""Servo-slack deadband (2026-11-28 round 3, opt-in: SLACK_W > 0).

Mechanism it targets (NOTES.md section 1): with position servos, a target u far inside an obstacle (hand pressed onto the bar /
table) is a flat direction of the cost: raising the target by less than the slack changes only the hidden press force, not the
state.  Allegro ramp plans keep the wrist target 20-50 mm below the blocked wrist (5-19 N press) for 40+ steps; J(plan + delta on
the wrist-z target) is flat for delta = 0..50 mm (s4), so LFDDP never finds the lift that a slow wrist raise from the same pinch
gives under the true law (held 79-84 mm).  The solver only finds a terminal one-step yank.

Term added to the stage cost of LiftedMultipleShootingTranscription (so the lifted IP, LFDDP and LPEC all see it; the true-law
judge and the success metric are untouched):
    SLACK_W * sum_{j in SLACK_ACT} relu(|F_j| - SLACK_F)^2,     F_j = kp_j (u_j + q0_j - q_j) - kv_j qdot_j   (servo force at x_k)
(with the damping term, steady motion costs nothing: only static presses / squeezes and accelerations beyond SLACK_F are charged)
q0_j = biasprm_j[0] / kp_j (the start-relative servo offset of bench_tasks), so F_j is the true static servo force.
SLACK_ACT: comma list of actuator ids (default: actuators 0,1,2 = wrist translation).  SLACK_F in N (or N m), default 3.
Requires IPPAS_EXPORT=''."""
import os
import numpy as np
import jax.numpy as jp


def apply():
  W = float(os.environ.get('SLACK_W', '0') or 0)
  if W <= 0:
    return
  from mujodico.examples.methods import transcription_lifted_multiple_shooting as tl
  cls = tl.LiftedMultipleShootingTranscription
  if getattr(cls, '_slack_patched', False):
    return
  assert os.environ.get('IPPAS_EXPORT', None) == '', 'slack_patch needs IPPAS_EXPORT=""'
  F0 = float(os.environ.get('SLACK_F', '3') or 3)
  acts = [int(a) for a in os.environ.get('SLACK_ACT', '0,1,2').split(',') if a.strip()]
  init0 = cls.__init__

  def __init__(self, task, *a, **k):
    init0(self, task, *a, **k)
    m = task.model
    kp = np.array([float(m.actuator_gainprm[i, 0]) for i in acts])
    q0 = np.array([float(m.actuator_biasprm[i, 0]) / float(m.actuator_gainprm[i, 0]) for i in acts])
    qa = np.array([int(m.jnt_qposadr[int(m.actuator_trnid[i, 0])]) for i in acts])
    va = np.array([m.nq + int(m.jnt_dofadr[int(m.actuator_trnid[i, 0])]) for i in acts])
    kv = np.array([-float(m.actuator_biasprm[i, 2]) for i in acts])
    assert all(int(m.actuator_trntype[i]) == 0 for i in acts), 'slack_patch: joint-transmission actuators only'
    kp_, q0_, qa_, ai_ = jp.asarray(kp), jp.asarray(q0), jp.asarray(qa, int), jp.asarray(acts, int)
    kv_, va_ = jp.asarray(kv), jp.asarray(va, int)
    st0 = self.stage_cost

    def stage_cost(x, w, params):
      F = kp_ * (w[ai_] + q0_ - x[qa_]) - kv_ * x[va_]
      return st0(x, w, params) + W * jp.sum(jp.maximum(jp.abs(F) - F0, 0.0) ** 2)

    self.stage_cost = stage_cost
    print(f'slack_patch: W {W} deadband {F0} on actuators {acts} (kp {kp.tolist()}, kv {kv.tolist()}, q0 {np.round(q0, 4).tolist()})', flush=True)

  cls.__init__ = __init__
  cls._slack_patched = True
