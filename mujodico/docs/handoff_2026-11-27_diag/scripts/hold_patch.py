"""Held goal (2026-11-27 diag): for tasks whose model has a 'clock' joint (diag_tasks.hold variants), the goal cost
(params.Qf: pose + at rest) is charged at the last K stages and at the final state with weight 1/(K+1) each, instead of
once at the final state.  K = task.HOLD_K (default env HOLD_K, 5).  The gate reads the clock (qpos = time exactly), so no
stage index is needed anywhere: only LiftedMultipleShootingTranscription.stage_cost / terminal_cost change, and every
solver that uses them (lifted IP, LFDDP, LPEC) sees the same objective.  Models without a clock: untouched (identity).
Boosts (params.Qf x 10^b) scale the hold terms as they scale the terminal cost.  Requires IPPAS_EXPORT=''."""
import os
import jax.numpy as jp


def apply():
  from mujodico.examples.methods import transcription_lifted_multiple_shooting as tl
  from mujodico.examples.methods import util
  cls = tl.LiftedMultipleShootingTranscription
  if getattr(cls, '_hold_patched', False):
    return
  assert os.environ.get('IPPAS_EXPORT', None) == '', 'hold_patch needs IPPAS_EXPORT=""'
  init0 = cls.__init__

  def __init__(self, task, *a, **k):
    init0(self, task, *a, **k)
    m = task.model
    try:
      j = m.joint('clock').id
    except KeyError:
      return
    ic = int(m.jnt_qposadr[j])
    K = int(getattr(task, 'HOLD_K', os.environ.get('HOLD_K', 5)))
    N = int(task.horizon); dt = float(m.opt.timestep)
    t_on = (N - K - 0.5) * dt          # stages k >= N - K
    qidx = task.quaternion_w_idxs
    st0, tc0 = self.stage_cost, self.terminal_cost
    wk = 1.0 / (K + 1)
    # 2026-11-28 HOLD_ROBOT=s: the hold window also charges the ACTUATED joint velocities (robot at rest), weights as the
    # at-rest goal (1 per (m/s)^2 slide, 0.1 per (rad/s)^2 hinge) x 40 (the Qf scale) x s, split over the K+1 window states
    hr = float(os.environ.get('HOLD_ROBOT', '0') or 0)
    import numpy as _np
    _jd, _jwt = [], []
    for a_ in range(m.nu):
      j_ = int(m.actuator_trnid[a_, 0])
      if int(m.jnt_type[j_]) in (2, 3):
        _jd.append(m.nq + int(m.jnt_dofadr[j_])); _jwt.append(1.0 if int(m.jnt_type[j_]) == 2 else 0.1)
    _pairs = sorted(set(zip(_jd, _jwt)))
    _jd = jp.asarray([p_[0] for p_ in _pairs], int); _jwt = jp.asarray([p_[1] for p_ in _pairs])
    def rob(x):
      return 40.0 * hr * jp.sum(_jwt * x[_jd] ** 2) if hr > 0 else 0.0

    def stage_cost(x, w, params):
      on = jp.where(x[ic] > t_on, 1.0, 0.0)
      return st0(x, w, params) + on * wk * (util.state_cost(params.Qf, params.x_goal, x, qidx) + rob(x))

    def terminal_cost(x, params):
      return tc0(x, params) - (1.0 - wk) * util.state_cost(params.Qf, params.x_goal, x, qidx) + wk * rob(x)

    self.stage_cost = stage_cost
    self.terminal_cost = terminal_cost
    self.hold = dict(K=K, t_on=t_on, clock_qpos=ic)
    print(f'hold_patch: robot-rest weight {hr}; goal held over the last {K} stages (clock qpos {ic}, t >= {t_on:.3f} s), weight 1/{K + 1} each', flush=True)

  cls.__init__ = __init__
  cls._hold_patched = True
