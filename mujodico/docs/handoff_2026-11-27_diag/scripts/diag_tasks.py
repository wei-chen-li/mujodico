"""Task variants for the 2026-11-27 diagnosis follow-up (handoff_2026-11-27_diag).  Import after bench_tasks + mech_tasks.

Held goal ('H' suffix): the model gets a passive CLOCK -- a contact-free body on a horizontal slide joint named 'clock',
appended last to the worldbody (all other joint / actuator indices unchanged), starting at qpos 0 with qvel 1, so its
position equals time exactly (no force acts on it).  hold_patch.py reads the clock in the stage cost and charges the
terminal goal cost (pose + at rest, Qf) over the last HOLD_K stages and the final state, each with weight 1/(HOLD_K+1).
A plan that holds the goal for the last HOLD_K*dt seconds pays exactly what it paid before; one that passes through the
goal at t = T earns only 1/(HOLD_K+1) of it.  The success metric (metric_Q at t = T) is unchanged; analysis scripts also
report the HELD metric = max of the metric over the last HOLD_K+1 states.

Grasped starts ('Grasped' suffix, transport isolation): the scene of GripperCubeStack seed s, rigidly rotated and
translated so that cube A sits at a fixed pose (xy (0.10, 0.08), yaw 0) with the gripper already closed on it (state
precomputed under the TRUE law, grasped_x0.npz, see make_grasped.py); B and the goal keep their pose relative to A.
Carry goal: A 8 cm up and halfway to B (as GripperCubeCarry); stack goal: A on B with yaw = B's yaw + 90 deg.
Horizon 60 x 0.05 s (the time the original witnesses leave after their grasp)."""
import os
import numpy as np
import bench_tasks as T
import embodiments as E
import mech_tasks as MT

HERE = os.path.dirname(os.path.abspath(__file__))
HOLD_K = int(os.environ.get('HOLD_K', '5'))
CLOCK_XML = """    <body name="clock" pos="0 0 -1">
      <joint name="clock" type="slide" axis="1 0 0" damping="0" armature="0" limited="false"/>
      <inertial pos="0 0 0" mass="1" diaginertia="1 1 1"/>
    </body>
"""
_CLOCK = [0]
_orig_scene = E.gripper_scene


def _scene(env_world, **kw):
  xml = _orig_scene(env_world, **kw)
  if _CLOCK[0] > 0:
    i = xml.rindex('  </worldbody>')
    xml = xml[:i] + CLOCK_XML + xml[i:]
  return xml


E.gripper_scene = _scene


def clock_index(m):
  """(qpos index, qvel index in x) of the clock joint, or None."""
  try:
    j = m.joint('clock').id
  except KeyError:
    return None
  return int(m.jnt_qposadr[j]), m.nq + int(m.jnt_dofadr[j])


def _set_clock(task):
  ci = clock_index(task.model)
  x0 = np.array(task.x_0, float); g = np.array(task.x_goal, float)
  x0[ci[0]] = 0.0; x0[ci[1]] = 1.0; g[ci[0]] = 0.0; g[ci[1]] = 1.0
  object.__setattr__(task, 'x_0', x0); object.__setattr__(task, 'x_goal', g)


def hold(base, tag='H'):
  class _H(base):
    HOLD_K = HOLD_K

    def __init__(self, seed=0):
      _CLOCK[0] += 1
      try:
        super().__init__(seed)
      finally:
        _CLOCK[0] -= 1
      _set_clock(self)
  _H.__name__ = _H.__qualname__ = base.__name__ + tag
  _H.__doc__ = f'{base.__name__} with a held goal over the last {HOLD_K} stages (clock joint; 2026-11-27 diag).'
  return T.register(_H)


# carry planning model with the light cube (FPJMR-style recipes on carry)
GripperCubeCarryM03 = MT._mass(MT.GripperCubeCarry, 'M03', 0.3)


# ---------------------------------------------------------------------------------------------------------------
# Grasped starts
# ---------------------------------------------------------------------------------------------------------------
PSTAR = np.array([0.10, 0.08])
ZG = T.CUBE_H + 0.035          # wrist z with the pad middle at the cube's mid-height (as the witnesses)


def _scene_pose(seed):
  """Seed s of GripperCubeStack, rigidly moved so that A is at PSTAR with yaw 0: returns (pa, pb, yb) in the new frame."""
  t = T.GripperCubeStack(seed); m = t.model
  a = T._qpos_adr(m, 'cubeA'); b = T._qpos_adr(m, 'cubeB'); x0 = np.asarray(t.x_0)
  ya = 2 * np.arctan2(x0[a + 6], x0[a + 3]); yb = 2 * np.arctan2(x0[b + 6], x0[b + 3])
  c, s = np.cos(-ya), np.sin(-ya)
  d = x0[b:b + 2] - x0[a:a + 2]
  pb = PSTAR + np.array([c * d[0] - s * d[1], s * d[0] + c * d[1]])
  return np.array([*PSTAR, x0[a + 2]]), np.array([*pb, x0[b + 2]]), yb - ya


class _GraspScene(T.GripperCubeStack):
  """Common base: A at PSTAR (yaw 0), B moved, wrist at the grasp pose (jaws open), seed-independent wrist start."""
  HORIZON = 60
  GOAL = 'stack'

  def __init__(self, seed=0):
    super().__init__(seed)
    m = self.model; a = T._qpos_adr(m, 'cubeA'); b = T._qpos_adr(m, 'cubeB'); w = T._qpos_adr(m, 'wx')
    pa, pb, yb = _scene_pose(seed)
    x0 = np.array(self.x_0, float)
    x0[a:a + 3] = pa; x0[a + 3:a + 7] = T.yaw_quat(0.0)
    x0[b:b + 3] = pb; x0[b + 3:b + 7] = T.yaw_quat(yb)
    x0[w:w + 6] = [pa[0], pa[1], ZG, 0.0, 0.0, 0.0]
    g = x0.copy()
    if self.GOAL == 'stack':
      g[a:a + 3] = pb + np.array([0, 0, 2 * T.CUBE_H]); g[a + 3:a + 7] = T.yaw_quat(yb + np.pi / 2)
    else:   # carry: 8 cm up, halfway to B
      g[a:a + 2] = 0.5 * (pa[:2] + pb[:2]); g[a + 2] = pa[2] + 0.08; g[a + 3:a + 7] = T.yaw_quat(0.0)
    u = np.array(self.u_ref, float); u[:6] = x0[w:w + 6]
    object.__setattr__(self, 'x_0', x0); object.__setattr__(self, 'x_goal', g); object.__setattr__(self, 'u_ref', u)


@T.register
class GripperCubeStackPregrasp60(_GraspScene):
  """Helper (make_grasped.py): jaws open around A at the grasp pose; servo offsets = this pose, jaws open."""
  def __init__(self, seed=0):
    super().__init__(seed)


@T.register
class GripperCubeCarryPregrasp60(_GraspScene):
  GOAL = 'carry'

  def __init__(self, seed=0):
    super().__init__(seed)


_GX0 = {}


def grasped_x0(seed):
  if not _GX0:
    f = os.path.join(HERE, 'grasped_x0.npz')
    if os.path.exists(f):
      z = np.load(f)
      _GX0.update({int(k[1:]): z[k] for k in z.files})
  return _GX0.get(int(seed))


class _Grasped(_GraspScene):
  """Start = the settled true-law grasp state of make_grasped.py (gripper closed on A, commanded closed); u_ref grip = closed."""
  def __init__(self, seed=0):
    super().__init__(seed)
    xs = grasped_x0(seed)
    if xs is None:
      raise RuntimeError(f'no grasped start for seed {seed}: run make_grasped.py')
    m = self.model
    x0 = np.array(self.x_0, float)
    b = T._qpos_adr(m, 'cubeB')
    keep_b = x0[b:b + 7].copy(); vb = m.nq + int(m.jnt_dofadr[m.joint('cubeB').id])
    # gripper + A from the settled grasp (B is far away and identical in it).  xs has no clock; the clock (if any) is the
    # LAST joint, so it is the last qpos and the last qvel entry
    c = 1 if clock_index(m) is not None else 0
    nq0, nv0 = m.nq - c, m.nv - c
    assert xs.shape[0] == nq0 + nv0, (xs.shape, nq0, nv0)
    x0[:nq0] = xs[:nq0]; x0[m.nq:m.nq + nv0] = xs[nq0:]
    x0[b:b + 7] = keep_b; x0[vb:vb + 6] = 0.0
    g = np.array(self.x_goal, float)
    u = np.array(self.u_ref, float); u[6:] = 0.0   # jaws commanded closed: the squeeze is the reference
    object.__setattr__(self, 'x_0', x0); object.__setattr__(self, 'x_goal', g); object.__setattr__(self, 'u_ref', u)


@T.register
class GripperCubeStackGrasped(_Grasped):
  def __init__(self, seed=0):
    super().__init__(seed)


@T.register
class GripperCubeCarryGrasped(_Grasped):
  GOAL = 'carry'

  def __init__(self, seed=0):
    super().__init__(seed)


for _b in (T.GripperCubeLift, MT.GripperCubeLiftM03, T.GripperCubeStack, MT.GripperCubeStackM03, MT.GripperCubeCarry,
           GripperCubeCarryM03, GripperCubeStackGrasped, GripperCubeCarryGrasped):
  globals()[_b.__name__ + 'H'] = hold(_b)


# ---------------------------------------------------------------------------------------------------------------
# Allegro bar: planning-only immovable bar (item 4).  PLAN_MODEL=AllegroBarLiftHeavy<k>: the bar's mass AND rotational
# inertia x k in the planning model; the judge keeps the true bar.  Same joints / bodies / actuators (support_patch check).
# ---------------------------------------------------------------------------------------------------------------
def _heavy_bar(base, k):
  class _HB(base):
    HK = k

    def __init__(self, seed=0):
      super().__init__(seed)
      import mujoco
      m = self.model; b = m.body('bar').id
      m.body_mass[b] *= self.HK; m.body_inertia[b] *= self.HK
      mujoco.mj_setConst(m, mujoco.MjData(m))
  _HB.__name__ = _HB.__qualname__ = f'{base.__name__}Heavy{k}'
  _HB.__doc__ = f'{base.__name__} with the bar mass and inertia x {k} (planning model only; 2026-11-27 diag).'
  return T.register(_HB)


if 'AllegroBarLift' in T.TASKS:
  for _k in (10, 100):
    globals()[f'AllegroBarLiftHeavy{_k}'] = _heavy_bar(T.TASKS['AllegroBarLift'], _k)


# ---------------------------------------------------------------------------------------------------------------
# Residual-goal premise test (item 5 follow-up): GripperCubeStackResZH seed s = GripperCubeStackH with the goal of a
# residual exploration from the stored K2 push plan of seed s (make_resz.py -> resz_goals.npz): A's xy / yaw and B's pose
# frozen at the push plan's final true-law state, A's height = the stack height.  Run with --from-us <K2 plan>.
# ---------------------------------------------------------------------------------------------------------------
_RZ = {}


class GripperCubeStackResZH(GripperCubeStackH):
  def __init__(self, seed=0):
    super().__init__(seed)
    if not _RZ:
      f = os.path.join(HERE, 'resz_goals.npz')
      if os.path.exists(f):
        z = np.load(f); _RZ.update({int(k[1:]): z[k] for k in z.files})
    gz = _RZ.get(int(seed))
    if gz is not None:
      g = np.array(self.x_goal, float); m = self.model
      for j in ('cubeA', 'cubeB'):
        qa = T._qpos_adr(m, j); g[qa:qa + 7] = gz[qa:qa + 7]
      object.__setattr__(self, 'x_goal', g)


T.register(GripperCubeStackResZH)
