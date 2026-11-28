"""Task variants for the 2026-11-28 fixes session (handoff_2026-11-28_fixes).  Imported by plfv_dump.py after diag_tasks.
Fix 2 (immovable objects in the first exploration):
  <Base>Heavy100   every scored free object (cubeA, cubeB / bar) mass and rotational inertia x 100 -- PLANNING model only
                   (PLAN_MODEL=..., PLAN_STAGE=2: the BLUR_SCHED early stage of the first exploration).
Fix 4 (transport of a grasped cube), variants of GripperCubeStackGrasped:
  ...Sym      A's goal yaw replaced by the equivalent (cube 90-deg symmetry) closest to A's start yaw: task-spec change
  ...StaticB  B's mass and inertia x 1000 in the TRUE task (B a fixed tower): decomposition only
  ...Mu07     robot-object (pad / cubeA box) friction x 0.7 -- PLANNING model only (PLAN_MODEL, no PLAN_STAGE): grip margin
  ...Ryaw     wrist rotation effort weights R[3:6] x 0.08 (acquisition ratio ~0.3 like the translations): task cost change"""
import numpy as np
import mujoco
import bench_tasks as T
import mech_tasks as MT
import diag_tasks as DT


def _scale_objects(m, names, k):
  for n in names:
    try:
      b = m.body(n).id
    except KeyError:
      continue
    m.body_mass[b] *= k; m.body_inertia[b] *= k
  mujoco.mj_setConst(m, mujoco.MjData(m))


def heavy(base, k=100, names=('cubeA', 'cubeB', 'bar'), tag=None):
  class _HV(base):
    HVK = k

    def __init__(self, seed=0):
      super().__init__(seed)
      _scale_objects(self.model, names, self.HVK)
  _HV.__name__ = _HV.__qualname__ = base.__name__ + (tag or f'Heavy{k}')
  _HV.__doc__ = f'{base.__name__}: objects {names} mass and inertia x {k} (planning model; 2026-11-28 fixes).'
  return T.register(_HV)


for _b in (T.GripperCubeStack, DT.GripperCubeStackH, T.GripperCubeLift, DT.GripperCubeLiftH, MT.GripperCubeCarry,
           DT.GripperCubeCarryH):
  globals()[_b.__name__ + 'Heavy100'] = heavy(_b)
if 'AllegroBarLift' in T.TASKS:
  for _k in (1000,):
    globals()[f'AllegroBarLiftHeavy{_k}'] = heavy(T.TASKS['AllegroBarLift'], _k, ('bar',))


def _sym(base):
  class _S(base):
    def __init__(self, seed=0):
      super().__init__(seed)
      m = self.model; a = T._qpos_adr(m, 'cubeA')
      x0 = np.asarray(self.x_0); g = np.array(self.x_goal, float)
      ya = 2 * np.arctan2(x0[a + 6], x0[a + 3]); yg = 2 * np.arctan2(g[a + 6], g[a + 3])
      k = np.round((ya - yg) / (np.pi / 2)); g[a + 3:a + 7] = T.yaw_quat(yg + k * np.pi / 2)
      object.__setattr__(self, 'x_goal', g)
  _S.__name__ = _S.__qualname__ = base.__name__ + 'Sym'
  return T.register(_S)


def _staticB(base):
  class _B(base):
    def __init__(self, seed=0):
      super().__init__(seed)
      _scale_objects(self.model, ('cubeB',), 1000.0)
  _B.__name__ = _B.__qualname__ = base.__name__ + 'StaticB'
  return T.register(_B)


def _mu(base, k=0.7):
  class _U(base):
    def __init__(self, seed=0):
      super().__init__(seed)
      m = self.model
      for n in ('pad0', 'pad1', 'padr0', 'padr1', 'cubeA', 'capA'):
        try:
          m.geom_friction[m.geom(n).id, 0] *= k
        except KeyError:
          pass
  _U.__name__ = _U.__qualname__ = base.__name__ + 'Mu07'
  return T.register(_U)


def _ryaw(base, k=0.08):
  class _R(base):
    def __init__(self, seed=0):
      super().__init__(seed)
      R = np.array(self.R, float, copy=True)
      for i in (3, 4, 5):
        R[i, i] *= k
      object.__setattr__(self, 'R', R)
  _R.__name__ = _R.__qualname__ = base.__name__ + 'Ryaw'
  return T.register(_R)


G = DT.GripperCubeStackGrasped
GripperCubeStackGraspedSym = _sym(G)
GripperCubeStackGraspedStaticB = _staticB(G)
GripperCubeStackGraspedMu07 = _mu(G)
GripperCubeStackGraspedRyaw = _ryaw(G)
GripperCubeStackGraspedSymRyaw = _ryaw(GripperCubeStackGraspedSym)
GripperCubeStackGraspedSymRyawMu07 = _mu(GripperCubeStackGraspedSymRyaw)   # planning model of the combined arm
# full (non-grasped) stack with the task-spec fixes, for later combination with fix 2
GripperCubeStackSym = _sym(T.GripperCubeStack)
GripperCubeStackSymRyaw = _ryaw(GripperCubeStackSym)
GripperCubeStackSymRyawHeavy100 = heavy(GripperCubeStackSymRyaw)


# ---------------------------------------------------------------------------------------------------------------
# Planning clearance margin on OBJECT-OBJECT contact geometry (04:45, from the grasped-stack failure analysis: plans carry
# A at exactly B's top height and catch B's top edge).  <Base>Infl<d>: B's collision box (the geom A's corner spheres hit)
# inflated by d mm on every side -- PLANNING model only (PLAN_MODEL, no PLAN_STAGE).  The plan keeps d mm of clearance
# from B's edges; at the goal A rests d mm high in the plan (metric cost 100 d^2: 0.0025 at 5 mm) and settles in the true law.
# ---------------------------------------------------------------------------------------------------------------
def _infl(base, dmm):
  class _I(base):
    DI = dmm * 1e-3

    def __init__(self, seed=0):
      super().__init__(seed)
      m = self.model; g = m.geom('cubeB').id
      m.geom_size[g, :3] += self.DI
      m.geom_rbound[g] = float(np.linalg.norm(m.geom_size[g, :3]))
  _I.__name__ = _I.__qualname__ = f'{base.__name__}Infl{dmm}'
  return T.register(_I)


for _b in (G, GripperCubeStackGraspedSym, T.GripperCubeStack, GripperCubeStackSym):
  for _d in (5, 10):
    globals()[f'{_b.__name__}Infl{_d}'] = _infl(_b, _d)


# 05:00 mass-ramp middle stages for the cube (analogue of the Allegro ABSR arm: x100 -> x10 -> true)
for _b in (T.GripperCubeStack, T.GripperCubeLift, MT.GripperCubeCarry):
  globals()[_b.__name__ + 'Heavy10'] = heavy(_b, 10)


# 05:10 held goal for the Allegro bar: the clock (diag_tasks) injected into the hand scene as into the gripper scene
try:
  import tasks_tools_a as _TA
  _orig_hand_scene = _TA.hand_scene

  def _hand_scene(env_world, **kw):
    xml = _orig_hand_scene(env_world, **kw)
    if DT._CLOCK[0] > 0:
      i = xml.rindex('  </worldbody>')
      xml = xml[:i] + DT.CLOCK_XML + xml[i:]
    return xml
  _TA.hand_scene = _hand_scene
  if 'AllegroBarLift' in T.TASKS:
    AllegroBarLiftH = DT.hold(T.TASKS['AllegroBarLift'])
    AllegroBarLiftHHeavy100 = heavy(AllegroBarLiftH, 100, ('bar',))
    AllegroBarLiftHHeavy10 = heavy(AllegroBarLiftH, 10, ('bar',))
except Exception as _e:
  print('fix_tasks: Allegro held variants not registered:', repr(_e))


# 05:20 decomposition: static B AND yaw goal modulo 90 (is B being dragged the remaining grasped-stack blocker?)
GripperCubeStackGraspedSymStaticB = _staticB(GripperCubeStackGraspedSym)


# 11:00 step 2 variants: held sym grasped stack; Allegro bar with a 4 s horizon (fallback: time to settle a pinch)
GripperCubeStackGraspedSymH = DT.hold(GripperCubeStackGraspedSym)
if 'AllegroBarLift' in T.TASKS:
  class AllegroBarLiftLong(T.TASKS['AllegroBarLift']):
    HORIZON = 100

    def __init__(self, seed=0):
      super().__init__(seed)
  T.register(AllegroBarLiftLong)
  AllegroBarLiftLongH = DT.hold(AllegroBarLiftLong)
  AllegroBarLiftLongHHeavy100 = heavy(AllegroBarLiftLongH, 100, ('bar',))
  AllegroBarLiftLongHHeavy10 = heavy(AllegroBarLiftLongH, 10, ('bar',))


# 11:20 finer mass ramp for the Allegro bar (x100 -> x30 -> x10 -> x3 -> true)
if 'AllegroBarLift' in T.TASKS:
  for _k in (30, 3):
    globals()[f'AllegroBarLiftHeavy{_k}'] = heavy(T.TASKS['AllegroBarLift'], _k, ('bar',))
    globals()[f'AllegroBarLiftHHeavy{_k}'] = heavy(AllegroBarLiftH, _k, ('bar',))


# 11:55 full stack with the sym held goal (robot-rest hold) and its planning models
GripperCubeStackSymH = DT.hold(GripperCubeStackSym)
GripperCubeStackSymHM03 = MT._mass(GripperCubeStackSymH, 'M03', 0.3)
GripperCubeStackSymHHeavy100 = heavy(GripperCubeStackSymH, 100)
GripperCubeStackSymHHeavy10 = heavy(GripperCubeStackSymH, 10)
