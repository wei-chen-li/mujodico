import mujoco
from mujodico.examples.tasks.task import Task
from mujodico.examples.tasks.task_playback import TaskPlayback
from mujodico.examples.tasks import util_uplot
import numpy as np


_XML = """
<mujoco model="fingers_sphere_2d">
  <custom>
    <text name="contact_approx" data="hunt-crossley"/>
    <numeric name="contact_smoothing" data="0.01"/>
  </custom>

  <option timestep="0.02"  />
  <option integrator="implicitfast" />
  <option iterations="20" tolerance="1e-5" />

  <default>
    <geom condim="3" friction="0.2" contype="0" conaffinity="0" />
  </default>

  <worldbody>
    <geom name="grid" type="plane" size="0 0 1" rgba="0.8 0.8 0.8 1" />

    <body name="left_link1" pos="-0.15 0 0">
      <joint name="left_joint1" type="hinge" range="-90 90" />
      <geom type="capsule" size="0.03" fromto="0 0 0 0 0.15 0" />

      <body name="left_link2" pos="0 0.15 0">
        <joint name="left_joint2" type="hinge" range="-100 100" />
        <geom type="capsule" size="0.03" fromto="0 0.06 0 0 0.15 0" contype="1" />
      </body>
    </body>

    <body name="right_link1" pos="0.15 0 0">
      <joint name="right_joint1" type="hinge" range="-90 90" />
      <geom type="capsule" size="0.03" fromto="0 0 0 0 0.15 0" />

      <body name="right_link2" pos="0 0.15 0">
        <joint name="right_joint2" type="hinge" range="-100 100" />
        <geom type="capsule" size="0.03" fromto="0 0.06 0 0 0.15 0" contype="1" />
      </body>
    </body>

    <body name="object" pos="0 0 0">
      <joint name="object_translate_x" type="slide" axis="1 0 0" damping="1" range="-0.5 0.5" />
      <joint name="object_translate_y" type="slide" axis="0 1 0" damping="1" range="-0.5 0.5" />
      <joint name="object_rotate" type="hinge" damping="0.025" />

      <geom type="sphere" size="0.08" rgba="0 0 1 1" conaffinity="1" />
      <geom name="angle_indicator" type="sphere" size="0.012" pos="0.05 0 0.05" rgba="0 0 0 1"
            contype="0" conaffinity="0" />
    </body>

  </worldbody>

  <actuator>
    <velocity name="left_joint1_vel" joint="left_joint1" kv="1" ctrlrange="-1 1" />
    <velocity name="left_joint2_vel" joint="left_joint2" kv="1" ctrlrange="-1 1" />
    <velocity name="right_joint1_vel" joint="right_joint1" kv="1" ctrlrange="-1 1" />
    <velocity name="right_joint2_vel" joint="right_joint2" kv="1" ctrlrange="-1 1" />
  </actuator>

</mujoco>
"""


class FingersSphere2d(Task):

  def __init__(self, seed=0):
    model = mujoco.MjModel.from_xml_string(_XML)
    horizon = 100

    x_0 = np.concatenate((
        np.deg2rad([30, -60, -30, 60]),
        [0.0, 0.25, 0.0],
        [0.0] * 7,
    ))
    x_goal = np.concatenate((
        [0.0] * 4,
        [0.0, 0.25, np.pi/2],
        [0.0] * 7,
    ))
    Q = np.diag(np.concatenate((
        [0.0] * 4,
        [5.0, 5.0, 0.1],
        [0.0] * 4,
        [0.01, 0.01, 0.001],
    )))
    Qf = Q * 100

    u_ref = np.array([0.0] * 4)
    R = np.eye(4) * 0.001


    super().__init__(
        model=model,
        horizon=horizon,
        x_0=x_0,
        x_goal=x_goal,
        Q=Q,
        Qf=Qf,
        u_ref=u_ref,
        R=R,
        planar_normal=(0.0, 0.0, 1.0),
    )

  def update_visualization(self, visualizer: TaskPlayback, traj: dict, k: int):
    super().update_visualization(visualizer, traj, k)

    xs = traj['xs']
    ts = np.arange(xs.shape[0]) * self.model.opt.timestep

    labels = ('X Position (m)', 'Y Position (m)', 'Angle (deg)')
    panels = []
    for object_dof, label in enumerate(labels):
      dof = 4 + object_dof
      values = xs[:, dof]
      goal = self.x_goal[dof]
      if object_dof == 2:
        values = np.rad2deg(values)
        goal = np.rad2deg(goal)
      panels.append(
          util_uplot.time_series_panel(
              ts,
              values,
              k + 1,
              ylabel=label,
              references=(util_uplot.ReferenceLine(goal),),
              xlabel='Time (sec)' if object_dof == 2 else '',
          )
      )
    visualizer.set_plot('trajectory', util_uplot.UplotFigure(tuple(panels)))


class FingersSphere2dRandomized(FingersSphere2d):
  """FingersSphere2d with a randomized goal rotation, for benchmarking.

  The goal angle is drawn uniformly from ``[20, 60]`` degrees with a random
  sign; the goal position and initial state are those of
  :class:`FingersSphere2d`.  Goals below ~18 deg are excluded because the
  initial state already meets the 0.01 goal-error tolerance there.  The
  object is damped (10 on translation, 0.1 on rotation instead of 1 and
  0.025): with the original damping, LMS methods knock the ball away rather
  than rotating it.  The initial guess is uninformative (``x_0`` held over
  the horizon; the base class interpolates toward the goal angle).

  Reference results (24 seeds, 300 iterations, success = planned goal error
  < 0.01), with the lifted methods at planning smoothing 1e-5 and
  ``mu_init=1e-3``: IP-PAS 96%, LMS-IPOPT 88%, single shooting 4%.  The
  default ``mu_init=0.1`` lets the barrier on the lifted contact forces
  dominate early iterations, and the fingers clamp the ball without
  rotating it.
  """

  GOAL_ANGLE_DEG = (20.0, 60.0)
  OBJECT_DAMPING = (10.0, 10.0, 0.1)

  def __init__(self, seed=0):
    super().__init__(seed)
    rng = np.random.default_rng(seed)
    angle = rng.uniform(*self.GOAL_ANGLE_DEG)
    if rng.uniform() < 0.5:
      angle = -angle
    x_goal = self.x_goal.copy()
    x_goal[6] = np.deg2rad(angle)
    # Frozen dataclass: the goal is set after the base constructor's checks
    # (the object's hinge is unbounded, so they still hold).
    object.__setattr__(self, 'x_goal', x_goal)
    self.model.dof_damping[4:7] = self.OBJECT_DAMPING

  @property
  def xs_init(self):
    return np.tile(self.x_0, (self.horizon + 1, 1))


if __name__ == '__main__':
  FingersSphere2d().print_summary()
