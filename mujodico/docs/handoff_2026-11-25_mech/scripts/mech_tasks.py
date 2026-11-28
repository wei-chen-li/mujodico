"""Task variants for the capsule-vs-cube mechanism study (2026-11-25, handoff_2026-11-25_mech).  Registered through
bench_tasks.register (start-relative servos, at-rest goal); nothing in bench_tasks.py is modified.
  Gripper{Cube,Capsule}LiftY0 / Y4 : the same task with object A shifted along the jaw axis (world y) by -8 / -4 cm, so that
      its lateral offset from the gripper's start is in [-3, 3] / [1, 7] cm instead of [5, 11] cm.  x, yaw, cube B, goal
      (8 cm up, at rest), cost, gripper start unchanged.  Tests the 'capture funnel' reading: the planner grasps an object
      that already lies ahead between the open jaws' line of approach, and cannot centre the gripper on one that does not."""
import numpy as np
import bench_tasks as T


def _shifted(base, tag, dy):
  class _S(base):
    DY = dy

    def __init__(self, seed=0):   # own __init__ so that register() wraps it
      super().__init__(seed)
      m = self.model; a = T._qpos_adr(m, 'cubeA')
      x0 = np.array(self.x_0, float); g = np.array(self.x_goal, float)
      x0[a + 1] += self.DY; g[a + 1] += self.DY
      object.__setattr__(self, 'x_0', x0); object.__setattr__(self, 'x_goal', g)
  _S.__name__ = _S.__qualname__ = base.__name__ + tag
  _S.__doc__ = f'{base.__name__} with object A shifted by {dy} m in y (mechanism variant, 2026-11-25).'
  return T.register(_S)


for _b in (T.GripperCubeLift, T.GripperCapsuleLift):
  for _tag, _dy in (('Y0', -0.08), ('Y4', -0.04)):
    globals()[_b.__name__ + _tag] = _shifted(_b, _tag, _dy)


# Jaw-command regularization (2026-11-25): R on the two jaw commands (deviation from the OPEN reference) raised from 0.1 to w.
# Tests whether the premature jaw closing of the exploration (each pad heads for its own nearest point of the object, so
# both jaws close onto the object's near side) is what keeps a flat-faced box from entering between the jaws.
def _rjaw(base, tag, w):
  class _R(base):
    RJ = w

    def __init__(self, seed=0):
      super().__init__(seed)
      R = np.array(self.R, float, copy=True)
      R[6:, 6:] = np.eye(R.shape[0] - 6) * self.RJ
      object.__setattr__(self, 'R', R)
  _R.__name__ = _R.__qualname__ = base.__name__ + tag
  _R.__doc__ = f'{base.__name__} with jaw-command weight R = {w} (mechanism variant, 2026-11-25).'
  return T.register(_R)


for _b in (T.GripperCubeLift, GripperCubeLiftY0):
  for _tag, _w in (('RJ10', 10.0), ('RJ100', 100.0)):
    globals()[_b.__name__ + _tag] = _rjaw(_b, _tag, _w)


# Object-mass variants (2026-11-27, HANDOFF_collapse_and_restoration.md): cube A's mass x s (rotational inertia unchanged).  Meant as PLANNING models
# only (PLAN_MODEL=GripperCubeLiftM03 [PLAN_STAGE=2]): at smoothing 1 a pad sphere at zero gap carries 0.23 N, so four spheres can
# barely hold the 0.98 N cube by friction and a hover straddle earns almost nothing; with the cube at 0.3 of its mass an opposed
# squeeze lifts at once, while a one-sided push still cannot (it needs the table's friction, which a lifted cube does not have).
def _mass(base, tag, s):
  class _M(base):
    MS = s

    def __init__(self, seed=0):
      super().__init__(seed)
      import mujoco
      m = self.model; b = m.body('cubeA').id
      m.body_mass[b] *= self.MS   # rotational inertia kept: 1 mN m is already 1.2 rad/s per step on the true cube
      mujoco.mj_setConst(m, mujoco.MjData(m))
  _M.__name__ = _M.__qualname__ = base.__name__ + tag
  _M.__doc__ = f'{base.__name__} with cube A mass x {s}, inertia unchanged (planning-model variant, 2026-11-27).'
  return T.register(_M)


for _tag, _s in (('M03', 0.3), ('M05', 0.5), ('M06', 0.6)):   # M06: middle stage of the nx mass ramp (2026-11-27)
  globals()['GripperCubeLift' + _tag] = _mass(T.GripperCubeLift, _tag, _s)
for _tag, _s in (('M03', 0.3), ('M06', 0.6)):   # 2026-11-27 (nx): planning models for the cube stack (cube A only; B keeps its mass)
  globals()['GripperCubeStack' + _tag] = _mass(T.GripperCubeStack, _tag, _s)


# Capsule stacking (2026-11-26, user request): GripperCubeStack with cube A replaced by the upright capsule of GripperCapsuleLift
# (same model / contacts / cost weights as GripperCapsuleLift: the capsule's 4 hidden feet touch the table AND cube B's box).
# Horizon and goal as GripperCubeStack: A centred on B's top (capsule feet on B's top face) with yaw = B's yaw + 90 deg, B
# undisturbed.  (The capsule's yaw is only visible through the cost; it follows the wrist once grasped, as the cube's does.)
class GripperCapsuleStack(T.GripperCapsuleLift):
  HORIZON = 90

  def __init__(self, seed=0):
    super().__init__(seed)
    m = self.model; a = T._qpos_adr(m, 'cubeA'); b = T._qpos_adr(m, 'cubeB')
    hz = T.CAP_R + self.HL
    g = np.array(self.x_0, float)
    pb = g[b:b + 3].copy(); qb = g[b + 3:b + 7]
    yb = 2 * np.arctan2(qb[3], qb[0])
    g[a:a + 3] = pb + np.array([0.0, 0.0, T.CUBE_H + hz])
    g[a + 3:a + 7] = T.yaw_quat(yb + np.pi / 2)
    object.__setattr__(self, 'x_goal', g)


GripperCapsuleStack.__doc__ = 'GripperCubeStack with the upright capsule of GripperCapsuleLift as object A (2026-11-26).'
GripperCapsuleStack = T.register(GripperCapsuleStack)


def _capsule_stack_witness(t):
  import witnesses as W
  from simtools import keyframes
  pa, qa = W._free(t, 'cubeA'); pb, qb = W._free(t, 'cubeB')
  hz = T.CAP_R + type(t).HL
  ya_cap = W._yaw(qa); yw0 = 0.0
  delta = ya_cap - yw0
  yg = W._yaw(t.x_goal[T._qpos_adr(t.model, 'cubeA') + 3:][:4])
  yw_place = (yg - delta + np.pi) % (2 * np.pi) - np.pi
  zg = hz + 0.035
  zp = 2 * T.CUBE_H + hz + 0.035 + 0.003
  kf = [(0.8, dict(a_wx=pa[0], a_wy=pa[1], a_wz=0.14, a_wrz=yw0)), (1.3, dict(a_wz=zg)), (1.6, dict(a_grip=0.0)),
        (2.1, dict(a_wz=zp + 0.03)), (3.0, dict(a_wx=pb[0], a_wy=pb[1], a_wrz=yw_place)), (3.5, dict(a_wz=zp)),
        (3.8, dict(a_grip=0.04)), (4.3, dict(a_wz=zp + 0.05))]
  return keyframes(t, kf)


try:
  import witnesses as _W
  _W.WITNESS['GripperCapsuleStack'] = _capsule_stack_witness
except Exception:   # witnesses imports bench_tasks; only analysis scripts need it
  pass


# Allegro grasp from a distance (2026-11-26, stretch goal): the AllegroHammer embodiment (Allegro on a 6-DoF wrist, palm down,
# same contact conventions) with the hammer replaced by a plain bar (capsule r 1.5 cm, 14 cm, 100 g, friction 1) lying on the
# table along the wrist's y axis on 4 hidden support spheres.  Hand starts 22 cm up and away with the fingers open
# (AllegroHammer's start).  Goal: lift the bar 8 cm, same xy and yaw, at rest.  Seeds: bar (x, y, yaw).
def _allegro_bar_lift():
  import tasks_tools_a as TA
  BAR_R, BAR_HL, RS = 0.015, 0.07, 0.004

  class AllegroBarLift(T.BenchTask):
    HORIZON = 75
    DT = 0.04
    FINGER_KP = 3.0
    LIFT = 0.08

    @classmethod
    def env(cls):
      c = 0.007
      sup = '\n'.join(f'      <geom name="bar_s{i}" type="sphere" size="{RS}" pos="{sx * c} {sy * 0.05} {-BAR_R + RS}" mass="0" '
                      f'contype="2" conaffinity="0" group="3"/>' for i, (sx, sy) in enumerate(((1, 1), (-1, 1), (1, -1), (-1, -1))))
      return '\n'.join([TA.table_geom(2 | 8), f"""    <body name="bar" pos="0 0 {BAR_R}">
      <freejoint name="bar"/>
      <geom name="bar" type="capsule" size="{BAR_R}" fromto="0 {-BAR_HL} 0 0 {BAR_HL} 0" mass="0.1" contype="1" conaffinity="0" rgba="0.6 0.4 0.2 1" friction="1"/>
{sup}
    </body>"""])

    def __init__(self, seed=0):
      rng = np.random.default_rng(7300 + seed)
      ranges = ((-0.4, 0.4), (-0.4, 0.4), (TA.WRIST_FLOOR, 0.4), (-1.6, 1.6), (-1.6, 1.6), (-3.2, 3.2))
      m = TA.hand_model(self.env(), ranges=ranges, timestep=self.DT, finger_kp=self.FINGER_KP)
      self.bar_xy = np.array([0.06, 0.0]) + rng.uniform(-0.02, 0.02, 2)
      self.bar_yaw = rng.uniform(-0.3, 0.3)
      nx = m.nq + m.nv; x0 = np.zeros(nx)
      a = T._qpos_adr(m, 'bar')
      x0[a:a + 3] = [*self.bar_xy, BAR_R - 1e-4]; x0[a + 3:a + 7] = T.yaw_quat(self.bar_yaw)
      w = T._qpos_adr(m, 'wx'); f = T._qpos_adr(m, 'ffj0')
      x0[w:w + 6] = [0.0, -0.05, 0.22, 0, 0, 0]
      self.q_open = TA.pinch_fingers(m, BAR_R, -0.03)
      x0[f:f + 16] = self.q_open
      g = x0.copy(); g[a + 2] += self.LIFT
      Q = T.pose_Q(m, 'bar', w_rot=0.0)   # axisymmetric bar: its roll about its own axis in the pinch is meaningless; position + rest only
      u_ref = np.concatenate([x0[w:w + 6], self.q_open])
      R = np.diag([1e-2] * 3 + [1e-3] * 3 + [1e-2] * 16)
      super().__init__(model=m, horizon=self.HORIZON, x_0=x0, x_goal=g, Q=Q, Qf=40 * Q, u_ref=u_ref, R=R, contact_smoothing=0.002)

    def witness(self):
      # pinch, lift; the lift height is corrected twice by the measured sag of the bar in the grasp (true-law rollouts)
      from simtools import keyframes, sim_true
      m = self.model; Rz = TA.rot_z(self.bar_yaw); a = T._qpos_adr(m, 'bar')
      wg = np.array([*self.bar_xy, BAR_R]) + Rz @ TA.PINCH_OFF
      qs = TA.pinch_fingers(m, BAR_R, 0.015)
      d = np.zeros(3)
      for _ in range(4):
        kf = [(0.6, TA._wrist_kf(wg + [0, 0, 0.04], self.bar_yaw)), (1.0, TA._wrist_kf(wg)), (1.5, TA.fingers_dict(qs)),
              (2.2, TA._wrist_kf(wg + [0, 0, self.LIFT] + d))]
        us = keyframes(self, kf)
        X = sim_true(self, us)
        d += self.x_goal[a:a + 3] - X[-1, a:a + 3]
      return us

  AllegroBarLift.__doc__ = 'Allegro (palm down, 6-DoF wrist) picks a bar off the table and lifts it 8 cm (2026-11-26 stretch task).'
  return T.register(AllegroBarLift)


try:
  AllegroBarLift = _allegro_bar_lift()
  try:
    import witnesses as _W
    _W.WITNESS['AllegroBarLift'] = lambda t: t.witness()
  except Exception:
    pass
except Exception as _e:   # the Allegro assets / IK helpers are only needed when this task is used
  print('mech_tasks: AllegroBarLift not registered:', repr(_e))


# Carry (2026-11-26, user question "lift it AND move it somewhere else"): the lift tasks with the goal moved: object A 8 cm up
# AND displaced to the midpoint between its start and cube B's xy (~11 cm away), at rest; B undisturbed; 90 steps (as the
# stack).  Unlike the stack goal, this one cannot be approached by pushing A along the table (the push local minimum of
# GripperCubeStack / GripperCapsuleStack under PLF-V).
def _carry(base, tag):
  class _C(base):
    HORIZON = 90

    def __init__(self, seed=0):
      super().__init__(seed)
      m = self.model; a = T._qpos_adr(m, 'cubeA'); b = T._qpos_adr(m, 'cubeB')
      g = np.array(self.x_goal, float)
      g[a:a + 2] = 0.5 * (np.asarray(self.x_0)[a:a + 2] + np.asarray(self.x_0)[b:b + 2])
      object.__setattr__(self, 'x_goal', g)
  _C.__name__ = _C.__qualname__ = tag
  _C.__doc__ = f'{base.__name__} with the goal 8 cm up AND moved halfway to cube B (xy), 90 steps (2026-11-26).'
  return T.register(_C)


GripperCubeCarry = _carry(T.GripperCubeLift, 'GripperCubeCarry')
GripperCapsuleCarry = _carry(T.GripperCapsuleLift, 'GripperCapsuleCarry')


def _carry_witness(t):
  import witnesses as W
  from simtools import keyframes, sim_true
  m = t.model; a = T._qpos_adr(m, 'cubeA')
  pa, qa = W._free(t, 'cubeA')
  cap = 'Capsule' in type(t).__name__
  zc = (T.CAP_R + type(t).HL) if cap else T.CUBE_H
  ya = 0.0 if cap else W._wrap_near(W._yaw(qa), 0.0)
  zg = zc + 0.035
  goal = np.asarray(t.x_goal)[a:a + 3]
  d = np.zeros(3)
  for _ in range(3):
    kf = [(0.8, dict(a_wx=pa[0], a_wy=pa[1], a_wz=zg + 0.07, a_wrz=ya)), (1.3, dict(a_wz=zg)), (1.6, dict(a_grip=0.0)),
          (2.2, dict(a_wz=zg + 0.08 + d[2])), (3.4, dict(a_wx=goal[0] + d[0], a_wy=goal[1] + d[1]))]
    us = keyframes(t, kf); X = sim_true(t, us)
    d += goal - X[-1, a:a + 3]
  return us


try:
  import witnesses as _W
  _W.WITNESS['GripperCubeCarry'] = _W.WITNESS['GripperCapsuleCarry'] = _carry_witness
except Exception:
  pass


# Goal reweighting (2026-11-26, user question for stack / carry: does a heavier z weight, or not rewarding xy progress on the
# way, keep the solver out of the push basin?).  Object A only; B and all other weights unchanged.
#   Z<k>   A's z position weight x k in the stage cost Q and the terminal Qf (hence also in metric_Q, which the at-rest
#          wrapper builds from Q afterwards: weights only increase, so metric < 0.01 here implies the original metric < 0.01;
#          rows still report this task's metric -- re-judge with the base task when comparing)
#   XYT    A's x, y position weight removed from the STAGE cost Q only (Qf and metric_Q keep it): xy is charged at t = T only,
#          so dragging A toward the goal early earns nothing along the way; z is still charged every stage.
def _reweight(base, tag, zw=1.0, xy_stage=True):
  class _V(base):
    def __init__(self, seed=0):
      super().__init__(seed)
      m = self.model; a = T._qpos_adr(m, 'cubeA')
      Q = np.array(self.Q, float, copy=True); Qf = np.array(self.Qf, float, copy=True)
      Q[a + 2, a + 2] *= zw; Qf[a + 2, a + 2] *= zw
      object.__setattr__(self, 'Q', Q); object.__setattr__(self, 'Qf', Qf)
      if not xy_stage:   # after the at-rest wrapper builds metric_Q from Q: see _V_xy below
        object.__setattr__(self, '_xy_stage_off', True)
  _V.__name__ = _V.__qualname__ = tag
  _V.__doc__ = f'{base.__name__} with object A z weight x{zw:g}' + ('' if xy_stage else ', no stage xy weight on A') + ' (2026-11-26).'
  cls = T.register(_V)
  if not xy_stage:   # zero A's stage xy weight AFTER the register wrapper (metric_Q / Qf built from the full Q first)
    init = cls.__init__
    def __init__(self, seed=0, _init=init):
      _init(self, seed)
      if getattr(self, '_init_depth', 0) == 0:
        m = self.model; a = T._qpos_adr(m, 'cubeA'); Q = np.array(self.Q, float, copy=True)
        Q[a, a] = Q[a + 1, a + 1] = 0.0
        object.__setattr__(self, 'Q', Q)
    cls.__init__ = __init__
  return cls


for _base in (GripperCapsuleCarry, GripperCapsuleStack, GripperCubeCarry):
  for _tag, _zw, _xy in (('Z10', 10.0, True), ('Z30', 30.0, True), ('Z100', 100.0, True), ('XYT', 1.0, False), ('Z10XYT', 10.0, False)):
    globals()[_base.__name__ + _tag] = _reweight(_base, _base.__name__ + _tag, _zw, _xy)


# Fixed-yaw controls (2026-11-26, section 15): GripperCubeLift with cube A's yaw set to a fixed angle relative to the jaw axis
# (the wrist starts at yaw 0, jaws along world y).  Yaw0 = GripperCubeLiftAligned; Yaw22 / Yaw45 present an increasingly
# diagonal cube to the approaching pads.  Tests the census finding that blurred-normal straddles appear only on seeds whose
# cube is misaligned by >= 17 deg.
def _yawed(tag, deg):
  class _Y(T.GripperCubeLift):
    YAW = np.radians(deg)

    def __init__(self, seed=0):
      super().__init__(seed)
      m = self.model; a = T._qpos_adr(m, 'cubeA')
      x0 = np.array(self.x_0, float, copy=True); g = np.array(self.x_goal, float, copy=True)
      x0[a + 3:a + 7] = T.yaw_quat(self.YAW); g[a + 3:a + 7] = T.yaw_quat(self.YAW)
      object.__setattr__(self, 'x_0', x0); object.__setattr__(self, 'x_goal', g)
  _Y.__name__ = _Y.__qualname__ = 'GripperCubeLift' + tag
  _Y.__doc__ = f'GripperCubeLift with cube A at yaw {deg} deg (fixed-yaw control, 2026-11-26).'
  return T.register(_Y)


for _tag, _deg in (('Yaw0', 0.0), ('Yaw22', 22.5), ('Yaw45', 45.0)):
  globals()['GripperCubeLift' + _tag] = _yawed(_tag, _deg)


# Finger-joint effort weight (2026-11-26 evening, HANDOFF_staged_exploration.md E-A1): AllegroBarLift with the 16 finger-joint
# entries of R multiplied by k for the whole solve (wrist entries unchanged).  Tests whether the control-effort weight is what
# keeps the thumb from closing during discovery (acquisition ratio mu / (R range^2) = 0.04 for finger joints at k = 1).
def _rfing(base, tag, k):
  class _F(base):
    RF = k

    def __init__(self, seed=0):   # own __init__ so that register() wraps it
      super().__init__(seed)
      R = np.array(self.R, float, copy=True)
      R[6:, 6:] = R[6:, 6:] * self.RF
      object.__setattr__(self, 'R', R)
  _F.__name__ = _F.__qualname__ = base.__name__ + tag
  _F.__doc__ = f'{base.__name__} with finger-joint effort weights x {k} (E-A1, 2026-11-26).'
  return T.register(_F)


if 'AllegroBarLift' in globals():
  for _tag, _k in (('RF01', 0.1), ('RF001', 0.01)):
    globals()['AllegroBarLift' + _tag] = _rfing(AllegroBarLift, _tag, _k)
