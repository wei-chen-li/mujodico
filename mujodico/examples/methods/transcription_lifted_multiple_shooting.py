import numpy as np
import jax.numpy as jp
from mujodico import trajopt
from mujodico.examples.methods import util
from mujodico.examples.methods.transcriptions import LiftedMultipleShootingTranscription as _MainTranscription
from mujodico.examples.tasks import Task


class LiftedMultipleShootingTranscription:

  def __new__(cls, task: Task, *args, **kwargs):
    if task.contact_smoothing is None and not args and kwargs.keys() <= {"mjx_float32"}:
      return _MainTranscription(task, **kwargs)
    return super().__new__(cls)

  def __init__(self, task: Task, contact_smoothing: float | None = None,
               sap_warmstart: bool = False,
               far_field_margin: float | None = None,
               lookahead_ref: float | None = None):
    if contact_smoothing is None:
      contact_smoothing = task.contact_smoothing * 0.001
    self.contact_smoothing = contact_smoothing
    dynamics, stage_equality, stage_inequality, w_bounds = \
    trajopt.lifted_shooting_transcription(
        mjmodel=task.model,
        contact_approximation=task.contact_approx,
        contact_smoothing=contact_smoothing,
        u_bounds=task.u_bounds,
        sap_warmstart=sap_warmstart,
        far_field_margin=far_field_margin,
        lookahead_ref=lookahead_ref,
    )

    def stage_cost(x, w, params):
      u = w[:task.nu]
      return (
          util.state_cost(params.Q, params.x_goal, x, task.quaternion_w_idxs)
          + util.control_cost(params.R, params.u_ref, u)
      )

    # Soft margin on limited actuated joints: sum(((q - center) / half_range)^8),
    # ~0 mid-range and steep near a limit.  Weighted by params.margin_w (0 = off).
    m = task.model
    jids = [int(m.actuator_trnid[a, 0]) for a in range(m.nu)
            if m.actuator_trntype[a] == 0 and m.jnt_limited[m.actuator_trnid[a, 0]]]
    m_idx = jp.asarray([int(m.jnt_qposadr[j]) for j in jids], dtype=int)
    m_c = jp.asarray([float(m.jnt_range[j].mean()) for j in jids])
    m_h = jp.asarray([float(np.diff(m.jnt_range[j])[0] / 2) for j in jids])

    def terminal_cost(x, params):
      c = util.state_cost(params.Qf, params.x_goal, x, task.quaternion_w_idxs)
      if len(jids):
        c = c + params.margin_w * jp.sum(((x[m_idx] - m_c) / m_h) ** 8)
      return c

    x_bounds = task.x_bounds

    self.stage_cost = stage_cost
    self.terminal_cost = terminal_cost
    self.dynamics = dynamics
    self.true_step = getattr(dynamics, 'true_step', None)
    self.stage_equality = stage_equality
    self.stage_inequality = stage_inequality
    self.x_bounds = x_bounds
    self.w_bounds = w_bounds
    self.N = task.horizon
    self.nx = task.nx
    self.nw = w_bounds[0].size

    self._task = task
    self.update(task)

  def update(self, task: Task):
    if type(task) is not type(self._task):
      raise ValueError('Updated task must be of the same class.')
    self._task = task
    self.params = util.TranscriptionParams(
        x_0=jp.asarray(task.x_0),
        x_goal=jp.asarray(task.x_goal),
        Q=jp.asarray(task.Q),
        Qf=jp.asarray(task.Qf),
        u_ref=jp.asarray(task.u_ref),
        R=jp.asarray(task.R),
        margin_w=jp.asarray(float(getattr(task, 'boundary_margin', 0.0))),
        aux_w=jp.asarray(1.0),
    )
