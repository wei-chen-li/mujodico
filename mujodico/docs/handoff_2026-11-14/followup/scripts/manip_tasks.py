"""New manipulation tasks (2026-11-18): Allegro jar opening and gripper book-to-shelf.

Registered in benchmark_ippas._EXTRA_TASKS (imported by hard_tasks).  Geometry uses only
collision pairs MJX supports; every pair that can touch is a real contact (no visual-only
geometry that matters), except the Allegro finger links, which the 'C' variants keep out
of the object with clearance constraints.
"""
import copy, os, tempfile
from pathlib import Path
import numpy as np
import mujoco
from mujodico.examples import benchmark_ippas as B
from mujodico.examples.tasks import Task
from mujodico.examples.tasks import allegro_ball as _ab

HERE = os.path.dirname(os.path.abspath(__file__))
ALLEGRO_DIR = Path(_ab.__file__).resolve().parent / 'models' / 'wonik_allegro'


def _from_xml_in(dirpath, xml):
  with tempfile.NamedTemporaryFile(mode='w', suffix='.xml', dir=dirpath, delete=False) as f:
    f.write(xml)
  try:
    return mujoco.MjModel.from_xml_path(f.name)
  finally:
    Path(f.name).unlink()


# --------------------------------------------------------------------------------------
# Allegro jar opening
# --------------------------------------------------------------------------------------
# Hand palm-up as in the ball tasks; gravity reversed (= hand above a jar on a table).
# The jar is fixed; the lid only turns (hinge), so it cannot be pulled off.  The seal is a
# detent: a spring-loaded plunger in the jar rim presses a nub (sphere) onto a seat on the
# lid's top face, between two 45-deg ridges.  Turning the lid makes a ridge push the nub up
# against the preloaded spring (breakaway torque ~ r * F_spring * tan(45 deg) plus
# friction); past the ridge the lid turns freely (hinge damping only).  Contact
# filtering: tips (conaffinity 1) touch the lid and jar wall (contype 1); the nub
# (contype 2) touches only the seat and ridges (conaffinity 2); the palm is excluded from the jar
# (box-cylinder is unsupported in MJX, and the palm cannot reach it).
JAR_C = np.array([-0.035, 0.0, 0.0])   # jar axis (x, y) in the hand frame
LID_Z = 0.062                           # lid centre height at rest
LID_R, LID_H = 0.040, 0.012             # lid radius, half height
NUB_R, NUB_RAD = 0.004, 0.030           # nub sphere radius, distance from the axis
RIDGE_DEG = 16.0                        # ridges at +-RIDGE_DEG around the nub
RIDGE_HALF = 0.0035                     # ridge half-diagonal (height it lifts the nub)


def jar_xml(preload=1.0, k=300.0, damping=0.003, frictionloss=0.0):
  nub_z = LID_H + 0.002                       # nub centre above the lid centre (rest)
  ridge_z = nub_z - NUB_R                     # ridge centre (lid frame): level with the nub bottom
  springref = -preload / k                    # plunger coordinate 0 = rest (nub on the seat)
  ridges = []
  for s in (-1, 1):
    a = np.deg2rad(s * RIDGE_DEG)
    p = [NUB_RAD * np.cos(a), NUB_RAD * np.sin(a), ridge_z]
    # box elongated radially (half 0.008) with a square cross-section rotated 45 deg about
    # the radial axis: a 45-deg ridge protruding RIDGE_HALF into the nub's path
    hs = (0.008, RIDGE_HALF / np.sqrt(2), RIDGE_HALF / np.sqrt(2))
    q_rad = np.array([np.cos(a / 2), 0, 0, np.sin(a / 2)])
    q45 = np.array([np.cos(np.pi / 8), np.sin(np.pi / 8), 0, 0])
    q = np.zeros(4); mujoco.mju_mulQuat(q, q_rad, q45)
    ridges.append(f'<geom name="ridge{s:+d}" type="box" size="{hs[0]:.5f} {hs[1]:.5f} {hs[2]:.5f}" '
                  f'pos="{p[0]:.5f} {p[1]:.5f} {p[2]:.5f}" quat="{q[0]:.6f} {q[1]:.6f} {q[2]:.6f} {q[3]:.6f}" '
                  f'contype="0" conaffinity="2" rgba="0.8 0.3 0.1 1" friction="0.3" mass="0"/>')
  rim_z = LID_Z + nub_z + NUB_R               # jar rim face (world z)
  jar_h = 0.06
  return f"""
<mujoco model="allegro jar">
  <option timestep="0.05" integrator="implicitfast" iterations="20" tolerance="1e-5" gravity="0 0 9.81"/>
  <include file="right_hand_paper.xml"/>
  <worldbody>
    <body name="lid" pos="{JAR_C[0]} {JAR_C[1]} {LID_Z}">
      <joint name="lid_turn" type="hinge" axis="0 0 1" damping="{damping}" frictionloss="{frictionloss}" armature="0.0005"/>
      <geom name="lid" type="cylinder" size="{LID_R} {LID_H}" mass="0.06" rgba="0.85 0.2 0.2 1" friction="1.0"
            contype="1" conaffinity="0"/>
      <geom name="seat" type="cylinder" size="0.036 0.001" pos="0 0 {ridge_z - 0.001:.5f}" contype="0" conaffinity="2"
            rgba="0.6 0.6 0.6 1" friction="0.3" mass="0"/>
      {ridges[0]}
      {ridges[1]}
      <geom name="lid_mark" type="box" size="0.012 0.003 0.001" pos="0.025 0 {-LID_H - 0.0005}" contype="0" conaffinity="0"
            rgba="1 1 1 1" mass="0"/>
    </body>
    <body name="jar" pos="0 0 0">
      <geom name="jar_wall" type="cylinder" size="0.037 {jar_h:.4f}" pos="{JAR_C[0]} {JAR_C[1]} {rim_z + jar_h:.5f}"
            contype="1" conaffinity="0" rgba="0.75 0.85 0.95 0.6" friction="0.7"/>
      <body name="plunger" pos="{JAR_C[0] + NUB_RAD} {JAR_C[1]} {LID_Z + nub_z:.5f}">
        <joint name="plunger" type="slide" axis="0 0 1" stiffness="{k}" springref="{springref:.5f}"
               damping="2" armature="0.05"/>
        <geom name="nub" type="sphere" size="{NUB_R}" mass="0.005" contype="2" conaffinity="0"
              rgba="0.1 0.1 0.1 1" friction="0.3"/>
      </body>
    </body>
  </worldbody>
  <contact>
    <exclude body1="palm" body2="lid"/>
    <exclude body1="palm" body2="jar"/>
    <exclude body1="palm" body2="plunger"/>
  </contact>
</mujoco>
"""


def jar_model(**kw):
  return _from_xml_in(ALLEGRO_DIR, jar_xml(**kw))


class AllegroJar(Task):
  """Turn a sealed jar lid by ANGLE_DEG (seeded) with the Allegro hand.  Cost: lid angle
  only.  The seal (detent) must be broken first; past it the lid turns freely."""
  ANGLE_DEG = (60.0, 90.0)
  HORIZON = 60
  DAMPING, FRICTIONLOSS = 0.003, 0.0   # lid hinge: ~free spin past the seal
  PRELOAD = 2.0   # breakaway ~0.12 Nm under the MJX law (1.0 -> 0.09, 4.0 -> 0.19 Nm)

  def __init__(self, seed=0):
    m = jar_model(preload=self.PRELOAD, damping=self.DAMPING, frictionloss=self.FRICTIONLOSS)
    d = mujoco.MjData(m)
    x0 = np.zeros(m.nq + m.nv)
    x0[:16] = np.load(os.path.join(HERE, 'jar_q0.npy')) if os.path.exists(os.path.join(HERE, 'jar_q0.npy')) \
        else np.deg2rad([0, 50, 60, 30, 0, 40, 60, 30, 0, 50, 60, 30, 30, 120, 80, 60])
    rng = np.random.default_rng(3000 + seed)
    ang = np.deg2rad(rng.uniform(*self.ANGLE_DEG))
    xg = x0.copy(); xg[16] = ang
    nx = m.nq + m.nv
    Q = np.zeros((nx, nx)); Q[16, 16] = 1.0   # success (cost < 0.01): within 5.7 deg
    super().__init__(model=m, horizon=self.HORIZON, x_0=x0, x_goal=xg, Q=Q, Qf=40 * Q,
                     u_ref=x0[:16].copy(), R=np.eye(16) * 0.01, contact_smoothing=0.002)


class AllegroJarLarge(AllegroJar):
  ANGLE_DEG = (150.0, 200.0)
  HORIZON = 100


class AllegroJarThread(AllegroJar):
  """Thread friction: the lid hinge has dry friction and viscous damping, so the lid only
  turns while it is driven (no flick-and-coast) and stays put when released; large angles
  need continuous finger gaiting."""
  DAMPING, FRICTIONLOSS = 0.05, 0.03


class AllegroJarThreadLarge(AllegroJarThread):
  ANGLE_DEG = (150.0, 200.0)
  HORIZON = 100


class AllegroJarThreadXLarge(AllegroJarThread):
  ANGLE_DEG = (270.0, 360.0)
  HORIZON = 160


class AllegroJarThreadFirm(AllegroJarThread):
  """Firmer thread: static friction 0.08 Nm (above what a returning fingertip drags with)
  and more damping, so the lid stays put between strokes and cannot be flicked."""
  DAMPING, FRICTIONLOSS = 0.1, 0.08


class AllegroJarThreadFirmLarge(AllegroJarThreadFirm):
  ANGLE_DEG = (150.0, 200.0)
  HORIZON = 100


B._EXTRA_TASKS.update({c.__name__: c for c in (AllegroJarThreadFirm, AllegroJarThreadFirmLarge)})
B._EXTRA_TASKS.update({c.__name__: c for c in (
    AllegroJar, AllegroJarLarge, AllegroJarThread, AllegroJarThreadLarge, AllegroJarThreadXLarge)})


# --------------------------------------------------------------------------------------
# Parallel-jaw gripper: book from table to shelf
# --------------------------------------------------------------------------------------
# A book lies face down on a table.  It is too thin to grasp from above, so it must be
# slid until it overhangs the table edge (x = 0), pinched from the side (one jaw under
# the overhang), rolled upright and lowered into a slot on a shelf.
# Gripper: gravity-compensated, velocity-actuated x/y/z slides + roll hinge (about x);
# two jaws on slides along the gripper z axis (limited so they cannot cross; the pads also
# touch each other); each pad collides through 3 spheres along x (palm: 2 spheres).  The
# pads point -x, so the gripper works from the shelf side of the book.  Contacts: book-table, book-pads, book-palm, pads-table, palm-table,
# book-shelf base/boards, pads/palm-shelf base.  Not modelled: pads/palm-boards.  A floor 30 cm below
# the table catches a dropped book.
BOOK = np.array([0.10, 0.07, 0.012])     # half sizes (length x, width y, thickness z)
SHELF_X, SHELF_TOP = 0.26, 0.10          # slot centre x, shelf base top z


def book_xml(pads_hit_table=True, virtual=False, lean=False, rows=3, cols=3, floor=True):
  bx, by, bz = BOOK
  gap = 0.008                              # slot clearance per side
  bt = 0.005                               # board half thickness
  book_spheres = '\n      '.join(
      f'<geom name="bs{i}{j}" type="sphere" size="{bz}" pos="{sx:.4f} {sy:.4f} 0" mass="0" contype="8" '
      f'conaffinity="0" rgba="0.15 0.35 0.7 0" group="3"/>'
      for i, sx in enumerate(np.linspace(-(bx - bz), bx - bz, rows)) for j, sy in enumerate(np.linspace(-(by - bz), by - bz, cols)))
  return f"""
<mujoco model="book shelf">
  <option timestep="0.05" integrator="implicitfast" iterations="20" tolerance="1e-5"/>
  <default>
    <geom condim="3" friction="0.6"/>
  </default>
  <worldbody>
    <light pos="0 0 1.5" dir="0 0 -1"/>
    <geom name="table" type="box" size="0.30 0.30 0.02" pos="-0.30 0 -0.02" rgba="0.55 0.4 0.3 1"
          contype="1" conaffinity="{12 if pads_hit_table else 8}" friction="0.4"/>
    <geom name="floor" type="plane" size="1 1 0.01" pos="0 0 -0.3" rgba="0.8 0.8 0.8 1" contype="0" conaffinity="{0 if (lean or not floor) else 8}"/>
    <body name="shelf" pos="{SHELF_X} 0 0">
      <geom name="shelf_base" type="box" size="{bx + 0.01} 0.06 0.01" pos="0 0 {SHELF_TOP - 0.01}" rgba="0.5 0.5 0.55 1"
            contype="1" conaffinity="12"/>
      <geom name="board_l" type="box" size="0.06 {bt} 0.05" pos="-0.035 {by * 0 + bz + gap + bt:.4f} {SHELF_TOP + 0.05}"
            rgba="0.5 0.5 0.55 1" contype="2" conaffinity="8"/>
      <geom name="board_r" type="box" size="0.06 {bt} 0.05" pos="-0.035 {-(bz + gap + bt):.4f} {SHELF_TOP + 0.05}"
            rgba="0.5 0.5 0.55 1" contype="2" conaffinity="8"/>
      <geom name="post" type="box" size="0.01 0.06 0.05" pos="0 0 {SHELF_TOP/2 - 0.01}" rgba="0.5 0.5 0.55 1"
            contype="0" conaffinity="0"/>
    </body>
    <body name="book" pos="-0.20 0 {bz}">
      <freejoint name="book"/>
      <!-- box: the surface the gripper spheres touch; spheres (radius = half thickness, on the
           mid-plane, so their hull is the book with rounded edges): contact with table/shelf -->
      <geom name="book" type="box" size="{bx} {by} {bz}" mass="0.2" rgba="0.15 0.35 0.7 1" contype="0" conaffinity="4"/>
      {book_spheres}
      <geom name="spine" type="box" size="{bx} 0.004 {bz + 0.0005}" pos="0 {-by + 0.004} 0" rgba="0.9 0.85 0.6 1"
            contype="0" conaffinity="0" mass="0"/>
    </body>
    <body name="gripper" pos="0 0 0" gravcomp="1">
      <joint name="gx" type="slide" axis="1 0 0" damping="0" armature="0.1"/>
      <joint name="gy" type="slide" axis="0 1 0" damping="0" armature="0.1"/>
      <joint name="gz" type="slide" axis="0 0 1" damping="0" armature="0.1"/>
      <joint name="groll" type="hinge" axis="1 0 0" damping="0" armature="0.002"/>
      <!-- collision geometry is spheres only: MJX sphere-box/sphere-sphere report true
           distances when separated (far-field gradient); capsule-box and box-box do not -->
      <geom name="palm" type="box" size="0.008 0.03 0.02" pos="0.014 0 0" mass="0.4" rgba="0.3 0.3 0.3 1"
            contype="0" conaffinity="0"/>
      <geom name="palm_c1" type="sphere" size="0.01" pos="0.012 0.018 0" mass="0" rgba="0.3 0.3 0.3 1" contype="4" conaffinity="0"/>
      <geom name="palm_c2" type="sphere" size="0.01" pos="0.012 -0.018 0" mass="0" rgba="0.3 0.3 0.3 1" contype="4" conaffinity="0"/>
      <body name="jaw_u" pos="0 0 0" gravcomp="1">
        <joint name="ju" type="slide" axis="0 0 1" armature="0.05" limited="true" range="0 0.035"/>
        <geom name="pad_u" type="capsule" fromto="-0.05 0 0.006 -0.005 0 0.006" size="0.0055" mass="0.05" rgba="0.9 0.6 0.1 1"
              contype="0" conaffinity="0"/>
        <geom name="pu1" type="sphere" size="0.006" pos="-0.05 0 0.006" mass="0" contype="4" conaffinity="{0 if lean else 16}" friction="1.0" rgba="0.9 0.6 0.1 1"/>
        <geom name="pu2" type="sphere" size="0.006" pos="-0.0275 0 0.006" mass="0" contype="4" conaffinity="{0 if lean else 16}" friction="1.0" rgba="0.9 0.6 0.1 1"/>
        <geom name="pu3" type="sphere" size="0.006" pos="-0.005 0 0.006" mass="0" contype="4" conaffinity="{0 if lean else 16}" friction="1.0" rgba="0.9 0.6 0.1 1"/>
      </body>
      <body name="jaw_l" pos="0 0 0" gravcomp="1">
        <joint name="jl" type="slide" axis="0 0 1" armature="0.05" limited="true" range="-0.035 0"/>
        <geom name="pad_l" type="capsule" fromto="-0.05 0 -0.006 -0.005 0 -0.006" size="0.0055" mass="0.05" rgba="0.9 0.6 0.1 1"
              contype="0" conaffinity="0"/>
        <geom name="pl1" type="sphere" size="0.006" pos="-0.05 0 -0.006" mass="0" contype="20" conaffinity="0" friction="1.0" rgba="0.9 0.6 0.1 1"/>
        <geom name="pl2" type="sphere" size="0.006" pos="-0.0275 0 -0.006" mass="0" contype="20" conaffinity="0" friction="1.0" rgba="0.9 0.6 0.1 1"/>
        <geom name="pl3" type="sphere" size="0.006" pos="-0.005 0 -0.006" mass="0" contype="20" conaffinity="0" friction="1.0" rgba="0.9 0.6 0.1 1"/>
      </body>
    </body>
  </worldbody>
  <contact>
    <exclude body1="gripper" body2="jaw_u"/>
    <exclude body1="gripper" body2="jaw_l"/>
  </contact>
  <actuator>
    <velocity name="vx" joint="gx" kv="60" ctrlrange="-0.4 0.4"/>
    <velocity name="vy" joint="gy" kv="60" ctrlrange="-0.4 0.4"/>
    <velocity name="vz" joint="gz" kv="60" ctrlrange="-0.4 0.4"/>
    <velocity name="vroll" joint="groll" kv="2" ctrlrange="-2.5 2.5"/>
    <velocity name="vju" joint="ju" kv="100" ctrlrange="-0.3 0.3"/>
    <velocity name="vjl" joint="jl" kv="100" ctrlrange="-0.3 0.3"/>
{VIRT if virtual else ''}
  </actuator>
</mujoco>
"""


# virtual wrench on the book (planning homotopy only; never executed): force in world
# frame, torque in the book frame
VIRT = '\n'.join(
    f'    <motor name="virt{i}" joint="book" gear="{" ".join("1" if j == i else "0" for j in range(6))}" '
    f'ctrlrange="{"-4 4" if i < 3 else "-0.4 0.4"}"/>' for i in range(6))


def book_model(**kw):
  return _from_xml_in(HERE, book_xml(**kw))


class GripperBookShelf(Task):
  """Book face-down on a table -> upright in a shelf slot.  State: book free joint (7+6),
  gripper x/y/z/roll + two jaws.  Cost: book pose only (position 100, orientation 1).
  `subgoals` (step, book pose) are task guidance for windowed planning: slid to overhang
  the edge, lifted, upright above the slot; the final goal is the book in the slot.
  Seeds perturb the book's start (x, y, yaw)."""
  HORIZON = 120

  PADS_HIT_TABLE = True
  VIRTUAL = False
  LEAN = False      # planning model without floor and pad-pad pairs (fewer lifted forces)
  ROWS, COLS, FLOOR = 3, 3, True   # book support spheres (rows along x, columns along y); floor below

  def __init__(self, seed=0):
    m = book_model(pads_hit_table=self.PADS_HIT_TABLE, virtual=self.VIRTUAL, lean=self.LEAN,
                   rows=self.ROWS, cols=self.COLS, floor=self.FLOOR)
    nq, nv = m.nq, m.nv
    rng = np.random.default_rng(4000 + seed)
    x0 = np.zeros(nq + nv)
    yaw = np.deg2rad(rng.uniform(-10, 10))
    # start 0.1 mm into the table: the unsmoothed law is singular at exactly zero distance
    x0[0:3] = [-0.20 + rng.uniform(-0.03, 0.03), rng.uniform(-0.03, 0.03), BOOK[2] - 1e-4]
    x0[3:7] = [np.cos(yaw / 2), 0, 0, np.sin(yaw / 2)]
    # gripper on the shelf side, above the book's front end, pads (pointing -x) open over it:
    # it can drag the book to the edge by friction and pinch the overhang without going around it
    x0[7:13] = [x0[0] + BOOK[0] + 0.015, x0[1], 0.07, 0.0, 0.02, -0.02]
    bz = BOOK[2]
    up = np.array([np.cos(np.pi / 4), np.sin(np.pi / 4), 0, 0])   # roll +90 deg about x
    flat = np.array([1.0, 0, 0, 0])
    def pose(p, q):
      x = x0.copy(); x[0:3] = p; x[3:7] = q; return x
    upright_z = SHELF_TOP + BOOK[1]
    xg = pose([0.25, 0.0, upright_z + 0.001], up)
    self_sub = [(30, pose([-0.035, 0.0, bz], flat)),
                (60, pose([-0.02, 0.0, bz + 0.04], flat)),
                (90, pose([0.25, 0.0, upright_z + 0.04], up))]
    nx = nq + nv
    Q = np.zeros((nx, nx)); Q[0, 0] = Q[1, 1] = Q[2, 2] = 100.0
    for i in range(3, 7): Q[i, i] = 1.0
    lb_ok = np.array([-1.0, -1.0, -1.0])
    super().__init__(model=m, horizon=self.HORIZON, x_0=x0, x_goal=xg, Q=Q, Qf=40 * Q,
                     u_ref=np.zeros(m.nu), R=np.eye(m.nu) * 0.01, contact_smoothing=0.002)
    object.__setattr__(self, 'subgoals', self_sub)


B._EXTRA_TASKS['GripperBookShelf'] = GripperBookShelf


class GripperBookShelfFree(GripperBookShelf):
  """No subgoals: cost on the book pose only (goal in the shelf).  Collision homotopy:
  the planner model has no pad/palm-table contact; instead exact box-sphere clearance
  (pad and palm spheres vs the table box) is an inequality, loosened by `clear_slack`
  (per WVCP phase) during discovery -- the pads may pass up to 3 cm into the table
  there -- and exact (>= 0) in every accepted phase.  Plans must be validated by replay
  in GripperBookShelf's model, which has the real pad-table contacts."""
  PADS_HIT_TABLE = False
  SLACK = (0.03, 0.0, 0.0, 0.0, 0.0)

  def __init__(self, seed=0):
    super().__init__(seed)
    m = self.model
    sph = [m.geom(n).id for n in ('pu1', 'pu2', 'pu3', 'pl1', 'pl2', 'pl3', 'palm_c1', 'palm_c2')]
    object.__setattr__(self, 'subgoals', [])
    object.__setattr__(self, 'clearance_spec', dict(boxes=[m.geom('table').id], spheres=sph, terminal_weight=1e3))
    object.__setattr__(self, 'clear_slack', list(self.SLACK))


class GripperBookShelfFreeNoSlack(GripperBookShelfFree):
  """Ablation: same formulation without the homotopy (clearance exact in every phase)."""
  SLACK = (0.0, 0.0, 0.0, 0.0, 0.0)


class GripperBookShelfVirt(GripperBookShelfFree):
  """GripperBookShelfFree + a virtual-wrench (contact-invariant) homotopy: six extra
  actuators push the book directly; their use is penalized by virt_w * |u_v/scale|^2 *
  (1 + (d_upper^2 + d_lower^2)/delta^2), d = distance of the upper / lower pad group to
  the book, so moving the book virtually pulls both jaws onto it.  virt_w is annealed
  up over the phases.  WVCP's true-law rollouts zero the virtual controls, so every
  acceptance / early-exit decision (and the stored plan) uses real actuation only."""
  VIRTUAL = True
  LEAN = True
  VIRT_W = (1e-2, 1e-1, 1.0, 10.0, 100.0)

  def __init__(self, seed=0):
    super().__init__(seed)
    m = self.model
    nr = 6
    object.__setattr__(self, 'virtual_spec', dict(
        object=m.geom('book').id, u_idx=list(range(nr, nr + 6)),
        fingers_a=[m.geom(n).id for n in ('pu1', 'pu2', 'pu3')],
        fingers_b=[m.geom(n).id for n in ('pl1', 'pl2', 'pl3')],
        scale=[1, 1, 1, 0.1, 0.1, 0.1], delta=0.01))
    object.__setattr__(self, 'virt_w', list(self.VIRT_W))
    object.__setattr__(self, 'n_real_u', nr)


class GripperBookShelfVirtHard(GripperBookShelfVirt):
  """Steeper anneal: virtual wrench effectively forbidden in the last phase."""
  VIRT_W = (1e-2, 1.0, 1e2, 1e4, 1e6)


class GripperBookShelfFreeLean(GripperBookShelfFree):
  """Baseline for GripperBookShelfVirt: same lean planning model, no virtual wrench."""
  LEAN = True


B._EXTRA_TASKS.update({c.__name__: c for c in (GripperBookShelfFree, GripperBookShelfFreeNoSlack, GripperBookShelfVirt, GripperBookShelfVirtHard, GripperBookShelfFreeLean)})


def _grasp_goal(t):
  """Final goal only: book flat, 7 cm overhanging the table edge, lifted 4 cm -- reachable
  only by holding it (pads on its top and bottom faces, gripper approaching from the side)."""
  g = t.x_0.copy(); g[0:3] = [-0.03, t.x_0[1], BOOK[2] + 0.04]; g[3:7] = [1.0, 0, 0, 0]
  object.__setattr__(t, 'x_goal', g); object.__setattr__(t, 'subgoals', [])


class GripperBookGrasp(GripperBookShelf):
  """Book face-down on the table -> grasped from the side and lifted at the edge (no shelf,
  no subgoals).  Full contact model (pads collide with the table)."""
  HORIZON = 60

  def __init__(self, seed=0):
    super().__init__(seed); _grasp_goal(self)


class GripperBookGraspFree(GripperBookShelfFree):
  """GripperBookGrasp with the collision homotopy (pads may pass 3 cm into the table during
  discovery, exact clearance in accepted phases); validate by replay in GripperBookGrasp."""
  HORIZON = 60

  def __init__(self, seed=0):
    super().__init__(seed); _grasp_goal(self)


B._EXTRA_TASKS.update({c.__name__: c for c in (GripperBookGrasp, GripperBookGraspFree)})


# --------------------------------------------------------------------------------------
# Book edge grasp: slide the book until a strip overhangs the table edge, then pinch that
# strip between the jaws and lift it.  Dense support (7 x 2 spheres) so the book stays
# flat while it overhangs (it tips only once its centre of mass passes the edge); no floor.
# --------------------------------------------------------------------------------------
EDGE_X = -0.04          # goal book centre x: 6 cm of the 20 cm book overhangs the edge (x = 0)
EDGE_LIFT = 0.03        # goal lift (m): only reachable by holding the book


class GripperBookEdge(GripperBookShelf):
  """Book flat on the table -> slid to overhang the edge, pinched from the side and lifted
  3 cm.  Final goal only (book pose); no subgoals."""
  HORIZON = 100
  ROWS, COLS, FLOOR = 7, 2, False

  def __init__(self, seed=0):
    super().__init__(seed)
    g = self.x_0.copy(); g[0:3] = [EDGE_X, self.x_0[1], BOOK[2] + EDGE_LIFT]   # keep the start yaw
    object.__setattr__(self, 'x_goal', g); object.__setattr__(self, 'subgoals', [])


class GripperBookEdgeStart(GripperBookEdge):
  """Grasp only: the book already overhangs the edge (centre near EDGE_X)."""
  HORIZON = 40

  def __init__(self, seed=0):
    super().__init__(seed)
    rng = np.random.default_rng(4100 + seed)
    x0 = self.x_0.copy(); x0[0] = EDGE_X + rng.uniform(-0.01, 0.01)
    x0[7] = x0[0] + BOOK[0] + 0.015
    object.__setattr__(self, 'x_0', x0)
    g = self.x_goal.copy(); g[0] = x0[0]; object.__setattr__(self, 'x_goal', g)


class GripperBookEdgeStartLong(GripperBookEdgeStart):
  """Grasp only with a 3 s horizon (for 2 s planning windows)."""
  HORIZON = 60


B._EXTRA_TASKS.update({c.__name__: c for c in (GripperBookEdge, GripperBookEdgeStart, GripperBookEdgeStartLong)})


# --------------------------------------------------------------------------------------
# Simplified, more robot-like gripper for the edge grasp: planar (x, z only; no y slide,
# no roll), position-servoed slides (holding still is u = current pose, no sag drift),
# no shelf, one grip command with the two jaws coupled symmetrically (equality jl = -ju), and
# rubber-like pad friction 1.5.  State: book free joint (7+6), gx, gz, ju, jl (+ vels).
def simple_gripper_xml(rows=7, cols=2, pad_mu=1.5):
  s = book_xml(rows=rows, cols=cols, floor=False)
  import re
  for j in ('gy', 'groll'):
    s = re.sub(rf'\s*<joint name="{j}"[^>]*/>', '', s)
  s = s.replace('friction="1.0"', f'friction="{pad_mu}"')
  s = re.sub(r'<body name="shelf".*?</body>', '', s, flags=re.S)   # not used by the edge task; it blocks the way around
  s = re.sub(r'<actuator>.*?</actuator>', """<equality>
    <joint joint1="jl" joint2="ju" polycoef="0 -1 0 0 0"/>
  </equality>
  <actuator>
    <position name="px" joint="gx" kp="400" kv="40" ctrlrange="-0.3 0.3" forcelimited="true" forcerange="-30 30"/>
    <position name="pz" joint="gz" kp="400" kv="40" ctrlrange="-0.1 0.2" forcelimited="true" forcerange="-30 30"/>
    <position name="pgrip" joint="ju" kp="2500" kv="40" ctrlrange="0 0.035" forcelimited="true" forcerange="-30 30"/>
  </actuator>""", s, flags=re.S)
  return s


class GripperBookEdgeSimple(Task):
  """GripperBookEdge with the simplified gripper (see simple_gripper_xml).  Goal: book slid
  to overhang the edge (centre at EDGE_X) and lifted EDGE_LIFT; book pose cost only."""
  HORIZON = 100
  START = False     # True: book already overhanging (grasp only)

  def __init__(self, seed=0):
    ref = GripperBookShelf.__new__(GripperBookShelf)   # reuse the seeded book start
    rng = np.random.default_rng(4000 + seed)
    yaw = np.deg2rad(rng.uniform(-10, 10))
    bx0 = [-0.20 + rng.uniform(-0.03, 0.03), rng.uniform(-0.03, 0.03), BOOK[2] - 1e-4]
    if self.START:
      bx0[0] = EDGE_X + np.random.default_rng(4100 + seed).uniform(-0.01, 0.01)
    m = _from_xml_in(HERE, simple_gripper_xml())
    nq, nv = m.nq, m.nv
    x0 = np.zeros(nq + nv)
    x0[0:3] = bx0; x0[3:7] = [np.cos(yaw / 2), 0, 0, np.sin(yaw / 2)]
    x0[7:11] = [bx0[0] + BOOK[0] + 0.015, 0.07, 0.02, -0.02]     # gx, gz, ju, jl
    g = x0.copy(); g[0:3] = [x0[0] if self.START else EDGE_X, x0[1], BOOK[2] + EDGE_LIFT]
    nx = nq + nv
    Q = np.zeros((nx, nx)); Q[0, 0] = Q[1, 1] = Q[2, 2] = 100.0
    for i in range(3, 7): Q[i, i] = 1.0
    super().__init__(model=m, horizon=self.HORIZON, x_0=x0, x_goal=g, Q=Q, Qf=40 * Q,
                     u_ref=np.zeros(m.nu), R=np.eye(m.nu) * 1e-4, contact_smoothing=0.002)
    object.__setattr__(self, 'subgoals', [])

  def u_hold(self, x):
    """Controls that hold the gripper where it is (position targets = current pose)."""
    return np.array([x[7], x[8], np.clip(x[9], 0.0, 0.035)])


class GripperBookEdgeSimpleStart(GripperBookEdgeSimple):
  HORIZON = 40
  START = True


B._EXTRA_TASKS.update({c.__name__: c for c in (GripperBookEdgeSimple, GripperBookEdgeSimpleStart)})
