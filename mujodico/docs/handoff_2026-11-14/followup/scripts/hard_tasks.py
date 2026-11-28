"""Harder start/goal variants of the benchmark tasks (registered into
benchmark_ippas._EXTRA_TASKS by the harness; the benchmark code is untouched)."""
import os
import numpy as np
from mujodico.examples import benchmark_ippas as B
from mujodico.examples.tasks import PushSphere2d, FingersSphere2dRandomized


class PushSphere2dHard(PushSphere2d):
  """Ball anywhere on an annulus (radius 0.15-0.45 m) around the goal; the
  pusher starts at (-0.1, -0.15), so it must often travel around the ball."""

  def __init__(self, seed=0):
    super().__init__(seed)
    rng = np.random.default_rng(1000 + seed)
    r, th = rng.uniform(0.15, 0.45), rng.uniform(-np.pi, np.pi)
    x_0 = self.x_0.copy()
    x_0[2:4] = [r * np.cos(th), r * np.sin(th)]
    if np.hypot(x_0[2] + 0.1, x_0[3] + 0.15) < 0.08:   # keep the bodies apart
      x_0[2:4] = -x_0[2:4]
    object.__setattr__(self, 'x_0', x_0)


class AllegroBallTableHard(B.AllegroBallTable):
  """Rotation +-(30-90) deg about z plus a +-1.5 cm goal translation, 30 steps."""

  def __init__(self, seed=0):
    super().__init__(seed)
    rng = np.random.default_rng(1000 + seed)
    ang = np.deg2rad(rng.uniform(30, 90) * rng.choice([-1, 1]))
    pos = rng.uniform([-0.015, -0.015, 0.0], [0.015, 0.015, 0.0])
    x_goal = self.x_goal.copy()
    x_goal[16:19] = self.x_0[16:19] + pos
    x_goal[19:23] = [np.cos(ang / 2), 0.0, 0.0, np.sin(ang / 2)]
    object.__setattr__(self, 'x_goal', x_goal)
    object.__setattr__(self, 'horizon', 30)


class FingersSphere2dRandomizedHard(FingersSphere2dRandomized):
  """Goal rotation +-(60-120) deg."""
  GOAL_ANGLE_DEG = (60.0, 120.0)


B._EXTRA_TASKS.update({c.__name__: c for c in (
    PushSphere2dHard, AllegroBallTableHard, FingersSphere2dRandomizedHard)})


class FingersSphere2dRandomizedHardLong(FingersSphere2dRandomizedHard):
  """As FingersSphere2dRandomizedHard with a 200-step (4 s) horizon."""

  def __init__(self, seed=0):
    super().__init__(seed)
    object.__setattr__(self, 'horizon', 200)


B._EXTRA_TASKS['FingersSphere2dRandomizedHardLong'] = FingersSphere2dRandomizedHardLong


class PushSquareKnobTableQS(B.PushSquareKnobTable):
  """Knob with a stage penalty on knob angular velocity (0.1 instead of 0.001):
  favours quasi-static push-and-hold over flick-and-coast. The success metric
  (xp.py) is evaluated with this task's Q, so it is reported against the
  ORIGINAL goal weights via `metric_Q`."""

  def __init__(self, seed=0):
    super().__init__(seed)
    object.__setattr__(self, "metric_Q", self.Q.copy())
    Q = self.Q.copy(); Q[5, 5] = 0.1
    object.__setattr__(self, 'Q', Q)


B._EXTRA_TASKS['PushSquareKnobTableQS'] = PushSquareKnobTableQS


class AllegroBallTableLarge(B.AllegroBallTable):
  """Stress test (2026-11-18): rotation +-(90-135) deg about z plus a +-1.5 cm
  goal translation, 80 steps (4 s).  Large enough that a single finger sweep
  (base joints +-27 deg) should not suffice."""
  ANGLE_DEG = (90.0, 135.0)
  HORIZON = 80
  QUAT_W = 1.0

  def __init__(self, seed=0):
    super().__init__(seed)
    rng = np.random.default_rng(2000 + seed)
    ang = np.deg2rad(rng.uniform(*self.ANGLE_DEG) * rng.choice([-1, 1]))
    pos = rng.uniform([-0.015, -0.015, 0.0], [0.015, 0.015, 0.0])
    x_goal = self.x_goal.copy()
    x_goal[16:19] = self.x_0[16:19] + pos
    x_goal[19:23] = [np.cos(ang / 2), 0.0, 0.0, np.sin(ang / 2)]
    object.__setattr__(self, 'x_goal', x_goal)
    object.__setattr__(self, 'horizon', self.HORIZON)
    # Rotation weight 10x the base task (0.1 -> 1.0): with 0.1 the 0.01
    # success threshold accepts ~37 deg of rotation error; with 1.0, ~11 deg.
    Q = self.Q.copy(); Q[19:23, 19:23] = np.diag([self.QUAT_W] * 4)
    object.__setattr__(self, 'Q', Q)
    object.__setattr__(self, 'Qf', Q * 40.0)


class AllegroBallTableXLarge(AllegroBallTableLarge):
  """As AllegroBallTableLarge with rotation +-(135-170) deg (below 180, where
  the quaternion goal direction becomes ambiguous)."""
  ANGLE_DEG = (135.0, 170.0)


class AllegroBallTableHardS(AllegroBallTableLarge):
  """Reference tier: AllegroBallTableHard's range (+-(30-90) deg, 30 steps)
  with the strict rotation weight of the Large tiers."""
  ANGLE_DEG = (30.0, 90.0)
  HORIZON = 30


B._EXTRA_TASKS.update({c.__name__: c for c in (
    AllegroBallTableLarge, AllegroBallTableXLarge, AllegroBallTableHardS)})


class AllegroBallTiltLarge(AllegroBallTableLarge):
  """Support-matters stress test (2026-11-18): the hand is tilted 45 deg toward the
  fingers (gravity rotated about the hand's y axis), so ~70% of the ball's weight
  presses it along the palm into the fingers; releasing the supporting fingers lets
  it slide off (75 deg and steeper: the initial pose cannot hold it at all).
  x_0 is the state reached after holding the base x_0 targets for 3 s under this
  gravity (true MJX law; final ball speed 0.003 m/s), saved in tilt45_x0.npy.
  Goal: the settled ball position (no translation) and the settled orientation
  rotated about the hand's z axis by +-(90-135) deg."""
  TILT_DEG = 45.0

  def __init__(self, seed=0):
    super().__init__(seed)
    import copy, os, mujoco
    m = copy.deepcopy(self.model)
    th = np.deg2rad(self.TILT_DEG)
    m.opt.gravity[:] = 9.81 * np.array([np.sin(th), 0.0, -np.cos(th)])
    object.__setattr__(self, 'model', m)
    x0 = np.load(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'tilt45_x0.npy'))
    x0[m.nq:] = 0.0                               # start at rest
    rng = np.random.default_rng(2000 + seed)
    ang = np.deg2rad(rng.uniform(*self.ANGLE_DEG) * rng.choice([-1, 1]))
    qz = np.array([np.cos(ang / 2), 0.0, 0.0, np.sin(ang / 2)])
    qg = np.zeros(4); mujoco.mju_mulQuat(qg, qz, x0[19:23])
    x_goal = self.x_goal.copy()
    x_goal[16:19] = x0[16:19]
    x_goal[19:23] = qg
    object.__setattr__(self, 'x_0', x0)
    object.__setattr__(self, 'x_goal', x_goal)


class AllegroBallTiltXLarge(AllegroBallTiltLarge):
  ANGLE_DEG = (135.0, 170.0)


B._EXTRA_TASKS.update({c.__name__: c for c in (AllegroBallTiltLarge, AllegroBallTiltXLarge)})


class AllegroBallPalmDownLarge(AllegroBallTableLarge):
  """Palm-down stress test (2026-11-18): gravity reversed (equivalent to turning the
  hand palm-down), the ball held by a synthesized four-fingertip grasp.  The grasp is
  a static SLSQP solution (joint angles, ball centre, fingertip forces >= 3 N in
  0.5-friction cones, force/torque balance against the reversed weight, servo targets
  u = q + (J^T f + gravity load)/kp within the control ranges); x_0 is the state after
  holding u for 6 s under the true MJX law (0.02 cm drift, 2e-4 m/s), saved in
  palmdown_x0.npy, and u (palmdown_u.npy) is the control reference.  Opening the
  hand drops the ball.  Goal: the settled ball position (no translation) and the
  settled orientation rotated about the hand's z axis."""
  GRASP = 'palmdown'   # 'palmdown_clr': grasp synthesized with link-ball clearance

  def __init__(self, seed=0):
    super().__init__(seed)
    import copy, os, mujoco
    m = copy.deepcopy(self.model)
    m.opt.gravity[:] = [0.0, 0.0, 9.81]
    object.__setattr__(self, 'model', m)
    here = os.path.dirname(os.path.abspath(__file__))
    x0 = np.load(os.path.join(here, self.GRASP + '_x0.npy')); x0[m.nq:] = 0.0
    u_hold = np.load(os.path.join(here, self.GRASP + '_u.npy'))
    rng = np.random.default_rng(2000 + seed)
    ang = np.deg2rad(rng.uniform(*self.ANGLE_DEG) * rng.choice([-1, 1]))
    qz = np.array([np.cos(ang / 2), 0.0, 0.0, np.sin(ang / 2)])
    qg = np.zeros(4); mujoco.mju_mulQuat(qg, qz, x0[19:23])
    x_goal = self.x_goal.copy(); x_goal[16:19] = x0[16:19]; x_goal[19:23] = qg
    object.__setattr__(self, 'x_0', x0)
    object.__setattr__(self, 'x_goal', x_goal)
    object.__setattr__(self, 'u_ref', u_hold.copy())


class AllegroBallPalmDownSmall(AllegroBallPalmDownLarge):
  ANGLE_DEG = (30.0, 60.0)
  HORIZON = 40


class AllegroBallPalmDownXLarge(AllegroBallPalmDownLarge):
  ANGLE_DEG = (135.0, 170.0)


B._EXTRA_TASKS.update({c.__name__: c for c in (
    AllegroBallPalmDownLarge, AllegroBallPalmDownSmall, AllegroBallPalmDownXLarge)})


# ---- Link-ball clearance variants (suffix 'C') ----------------------------
# The Allegro model only collides through the tip spheres and the palm box;
# the finger links are visual-only and pass through the ball.  'C' variants
# add exact box-sphere clearance inequalities (link boxes vs ball, from q)
# to the planner -- no extra contact pairs, no inflated geometry.
def allegro_clearance_spec(m):
  ball = [g for g in range(m.ngeom) if m.body(m.geom_bodyid[g]).name == 'object'
          and (m.geom_contype[g] or m.geom_conaffinity[g])]
  boxes = [g for g in range(m.ngeom) if int(m.geom_type[g]) == 6 and m.geom_bodyid[g] != 0
           and not (m.geom_contype[g] or m.geom_conaffinity[g])
           and m.body(m.geom_bodyid[g]).name[:3] in ('ff_', 'mf_', 'rf_', 'th_')]
  spec = dict(boxes=boxes, spheres=ball)
  if os.environ.get('CLR_TW') is not None:   # terminal clearance penalty weight override
    spec['terminal_weight'] = float(os.environ['CLR_TW'])
  return spec


def _with_clearance(cls):
  if issubclass(cls, AllegroBallPalmDownLarge):   # the original grasp penetrates: use the clear one
    cls = type(cls.__name__ + 'Clr', (cls,), dict(GRASP='palmdown_clr'))
  def make(seed, _cls=cls):
    t = _cls(seed)
    object.__setattr__(t, 'clearance_spec', allegro_clearance_spec(t.model))
    return t
  make.__name__ = cls.__name__.replace('Clr', '') + 'C'
  return make


for _c in (AllegroBallTableHardS, AllegroBallTableLarge, AllegroBallTableXLarge,
           AllegroBallTiltLarge, AllegroBallTiltXLarge,
           AllegroBallPalmDownSmall, AllegroBallPalmDownLarge, AllegroBallPalmDownXLarge):
  B._EXTRA_TASKS[_c.__name__ + 'C'] = _with_clearance(_c)
import manip_tasks  # noqa: E402,F401  (registers jar/book tasks)


def jar_clearance_spec(m):
  """Link boxes vs the lid and jar-wall cylinders (box-cylinder clearance)."""
  spec = allegro_clearance_spec(m)
  spec['spheres'] = []
  spec['cylinders'] = [m.geom('lid').id, m.geom('jar_wall').id]
  spec.setdefault('terminal_weight', 1e3)   # 1e5 made final palm-down solves fail (2026-11-19)
  return spec


def _jar_with_clearance(cls):
  def make(seed, _cls=cls):
    t = _cls(seed)
    object.__setattr__(t, 'clearance_spec', jar_clearance_spec(t.model))
    return t
  make.__name__ = cls.__name__ + 'C'
  return make


for _c in (manip_tasks.AllegroJar, manip_tasks.AllegroJarLarge, manip_tasks.AllegroJarThread,
           manip_tasks.AllegroJarThreadLarge, manip_tasks.AllegroJarThreadXLarge,
           manip_tasks.AllegroJarThreadFirm, manip_tasks.AllegroJarThreadFirmLarge):
  B._EXTRA_TASKS[_c.__name__ + 'C'] = _jar_with_clearance(_c)
