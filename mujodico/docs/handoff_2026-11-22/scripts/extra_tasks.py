"""Extra benchmark tasks (registered in benchmark_ippas._EXTRA_TASKS on import).

PushT2d: planar T-pushing.  A sphere pusher (velocity-actuated, as in PushBox2d) must push a T-shaped block
(bar + stem, one rigid body with x, y, yaw joints) to the origin at yaw 0 from a seeded random pose.
Goal cost (success < 0.01): 5 (x^2 + y^2) + 0.5 yaw^2  ->  ~4.5 cm and ~8 deg.
PushT2dHard: larger initial yaw (up to +-150 deg) and a longer horizon.
"""
import mujoco
import numpy as np
from mujodico.examples import benchmark_ippas as B
from mujodico.examples.tasks.task import Task

_T_XML = """
<mujoco model="push_t_2d">
  <option timestep="0.05" />
  <option integrator="implicitfast" />
  <option iterations="20" tolerance="1e-5" />
  <default>
    <geom condim="1" />
  </default>
  <worldbody>
    <body name="pusher" pos="0 0 0">
      <joint name="pusher_slide_x" type="slide" axis="1 0 0" range="-1 1" />
      <joint name="pusher_slide_y" type="slide" axis="0 1 0" range="-1 1" />
      <geom name="pusher_geom" type="sphere" size="0.03" rgba="1 0 0 1" />
    </body>
    <body name="object" pos="0 0 0">
      <joint name="object_slide_x" type="slide" axis="1 0 0" range="-1 1" damping="20" />
      <joint name="object_slide_y" type="slide" axis="0 1 0" range="-1 1" damping="20" />
      <joint name="object_rotate" type="hinge" damping="0.4" />
      <geom name="t_bar" type="box" size="0.12 0.03 0.05" pos="0 0.06 0" rgba="0 0 1 1" />
      <geom name="t_stem" type="box" size="0.03 0.09 0.05" pos="0 -0.06 0" rgba="0 0 1 1" />
    </body>
  </worldbody>
  <actuator>
    <velocity name="pusher_vel_x" joint="pusher_slide_x" kv="10" ctrlrange="-0.5 0.5" />
    <velocity name="pusher_vel_y" joint="pusher_slide_y" kv="10" ctrlrange="-0.5 0.5" />
  </actuator>
</mujoco>
"""


class PushT2d(Task):
  YAW = 1.0          # initial yaw drawn from [-YAW, YAW]
  HORIZON = 100

  def __init__(self, seed=0):
    model = mujoco.MjModel.from_xml_string(_T_XML)
    rng = np.random.default_rng(seed)
    x_0 = np.concatenate(([-0.1, -0.2], rng.uniform([0.1, 0.05, -self.YAW], [0.3, 0.25, self.YAW]), [0.0] * 5))
    x_goal = np.zeros(10)
    Q = np.diag([0.0, 0.0, 5.0, 5.0, 0.5, 0.0, 0.0, 0.01, 0.01, 0.001])
    super().__init__(model=model, horizon=self.HORIZON, x_0=x_0, x_goal=x_goal, Q=Q, Qf=Q * 80,
                     u_ref=np.zeros(2), R=np.eye(2) * 0.01, contact_smoothing=0.02)


class PushT2dHard(PushT2d):
  YAW = 2.6
  HORIZON = 140


B._EXTRA_TASKS.update({'PushT2d': PushT2d, 'PushT2dHard': PushT2dHard})


class PushT2dHardLong(PushT2dHard):
  """Diagnostic only: PushT2dHard with a longer horizon (is the 140-step horizon the binding limit?)."""
  HORIZON = 220


B._EXTRA_TASKS['PushT2dHardLong'] = PushT2dHardLong


# ---- yaw-weight study (2026-11-22): planning cost yaw weight w, success judged with the task's own metric ----
def _yaw_variant(base, w, name):
  class V(base):
    def __init__(self, seed=0):
      super().__init__(seed)
      Q0 = np.asarray(self.Q)
      Q = np.array(Q0, copy=True); Q[4, 4] = w
      object.__setattr__(self, 'metric_Q', type(self.Q)(Q0) if not isinstance(self.Q, np.ndarray) else Q0.copy())  # success metric unchanged
      object.__setattr__(self, 'Q', type(self.Q)(Q) if not isinstance(self.Q, np.ndarray) else Q)        # frozen dataclass
      object.__setattr__(self, 'Qf', type(self.Qf)(Q * 80) if not isinstance(self.Qf, np.ndarray) else Q * 80)
  V.__name__ = name
  return V


from mujodico.examples.tasks.push_box_2d import PushBox2d as _PB
for _b, _w, _n in [(PushT2d, 0.1, 'PushT2dYaw01'), (PushT2d, 0.2, 'PushT2dYaw02'),
                   (PushT2dHard, 0.1, 'PushT2dHardYaw01'), (PushT2dHard, 0.2, 'PushT2dHardYaw02'),
                   (_PB, 0.5, 'PushBox2dYaw05')]:
  B._EXTRA_TASKS[_n] = _yaw_variant(_b, _w, _n)
