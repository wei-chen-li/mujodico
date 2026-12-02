"""2026-11-29 PACE session: problem-setup variants of the held, yaw-sym cube stack (GripperCubeStackSymH), one change each.

Mechanism (NOTES.md section 5): full SymH runs fail by (a) the push basin -- A dragged into B's side, B shoved ~23 mm, metric
0.37-0.56 -- or (b) carries that land A 9-51 mm off B's centre after A's corner catches B's side and shoves B.
  FixB      B (5 cm cube) held fixed by dof damping (as GripperCapsuleStackFB) and removed from the cost.
  Plat15    B = fixed 15 x 15 cm platform, 5 cm high (same top height), out of the cost; A's goal = platform centre.
  Shelf15   Plat15 with A's xy weight 1 (z stays 100): 'put A anywhere on the shelf' (7.5 cm off centre costs 0.0056 < 0.01).
  MuA15     A's corner spheres friction 1.5 (A-table and A-B contact friction 0.7 -> 1.5; contact friction = max of the pair).
  MassA3    A mass x 3 (300 g), inertia scaled with it.
Each base X gets XH (held goal, robot rest: diag_tasks.hold) and XHHeavy100 (planning model: A, B mass and inertia x 100).
"""
import numpy as np
import mujoco
import bench_tasks as T
import diag_tasks as DT
import fix_tasks as FT


def _fix_b(m):
  jb = m.joint('cubeB').id; da = int(m.jnt_dofadr[jb])
  m.dof_damping[da:da + 3] = 1e5; m.dof_damping[da + 3:da + 6] = 1e3


def _a_only_cost(task, xy_w=100.0):
  m = task.model; a = T._qpos_adr(m, 'cubeA')
  Q = np.array(T.pose_Q(m, 'cubeA'), float); i = T._qpos_adr(m, 'cubeA')
  Q[i, i] = Q[i + 1, i + 1] = xy_w
  object.__setattr__(task, 'Q', Q); object.__setattr__(task, 'Qf', 40 * Q)


def _platform(m, half=0.075):
  g = m.geom('cubeB').id
  m.geom_size[g, :2] = half
  m.geom_rbound[g] = float(np.linalg.norm(m.geom_size[g]))
  if hasattr(m, 'geom_aabb'):
    m.geom_aabb[g, 3:] = m.geom_size[g]


class GripperCubeStackSymFixB(FT.GripperCubeStackSym):
  def __init__(self, seed=0):
    super().__init__(seed); _fix_b(self.model); _a_only_cost(self)


class GripperCubeStackSymPlat15(FT.GripperCubeStackSym):
  def __init__(self, seed=0):
    super().__init__(seed); _platform(self.model); _fix_b(self.model); _a_only_cost(self)


class GripperCubeStackSymShelf15(FT.GripperCubeStackSym):
  def __init__(self, seed=0):
    super().__init__(seed); _platform(self.model); _fix_b(self.model); _a_only_cost(self, xy_w=1.0)


class GripperCubeStackSymMuA15(FT.GripperCubeStackSym):
  def __init__(self, seed=0):
    super().__init__(seed)
    m = self.model
    for i in range(m.ngeom):
      n = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, i) or ''
      if n.startswith('cubeA_c'):
        m.geom_friction[i, 0] = 1.5


class GripperCubeStackSymMassA3(FT.GripperCubeStackSym):
  def __init__(self, seed=0):
    super().__init__(seed)
    m = self.model; b = m.body('cubeA').id
    m.body_mass[b] *= 3; m.body_inertia[b] *= 3
    mujoco.mj_setConst(m, mujoco.MjData(m))


for _c in (GripperCubeStackSymFixB, GripperCubeStackSymPlat15, GripperCubeStackSymShelf15, GripperCubeStackSymMuA15,
           GripperCubeStackSymMassA3):
  _r = T.register(_c); globals()[_c.__name__] = _r
  _h = DT.hold(_r); globals()[_h.__name__] = _h
  _hh = FT.heavy(_h, 100, ('cubeA', 'cubeB')); globals()[_hh.__name__] = _hh


# Stage-1 planning models of the lift recipe (FPJMR: cube A mass x 0.3, inertia unchanged, no force cap): at smoothing 1 the
# smoothed pad forces can lift A, so a grasp-and-lift is representable in stage 1 (16:30, user: target the stage-1 failure).
import mech_tasks as MT
for _n in ('GripperCubeStackSymShelf15H', 'GripperCubeStackSymPlat15H'):
  _m = MT._mass(globals()[_n], 'M03', 0.3); globals()[_m.__name__] = _m
GripperCubeStackSymHM03 = getattr(FT, 'GripperCubeStackSymHM03')   # existing (fix_tasks)


# Planning grip margin (17:40, user): pad + cube A box friction x 0.5 in the PLANNING models (contact friction = max of the pair:
# 1.2 -> 0.6), so plans must squeeze with a 2x margin; judge keeps the true friction.  Used via PLAN_MODEL_REST (support_patch).
def _mu_scale(base, k, tag):
  class _U(base):
    def __init__(self, seed=0):
      super().__init__(seed)
      m = self.model
      for n in ('pad0', 'pad1', 'padr0', 'padr1', 'cubeA'):
        m.geom_friction[m.geom(n).id, 0] *= k
  _U.__name__ = _U.__qualname__ = base.__name__ + tag
  return T.register(_U)
for _n in ('GripperCubeStackSymShelf15H', 'GripperCubeStackSymShelf15HM03'):
  _u = _mu_scale(globals()[_n], 0.5, 'Mu05'); globals()[_u.__name__] = _u


# 18:15: Shelf15 (xy weight 1) has a loophole -- A held in the air BESIDE the platform at shelf height (xy error ~100 mm) scores ~0.01.
# W4: xy weight 4, so the success region (< 0.01) is A's centre within 50 mm of the platform centre = A fully on the 15 cm platform.
class GripperCubeStackSymShelf15W4(FT.GripperCubeStackSym):
  def __init__(self, seed=0):
    super().__init__(seed); _platform(self.model); _fix_b(self.model); _a_only_cost(self, xy_w=4.0)
GripperCubeStackSymShelf15W4 = T.register(GripperCubeStackSymShelf15W4)
GripperCubeStackSymShelf15W4H = DT.hold(GripperCubeStackSymShelf15W4)
GripperCubeStackSymShelf15W4HM03 = MT._mass(GripperCubeStackSymShelf15W4H, 'M03', 0.3)


# ---------------------------------------------------------------------------------------------------------------------------
# 19:10 (user): BIG IMMOVABLE BLOCK.  B = axis-aligned block, half-width HW, 5 cm tall, fixed (dof damping), out of the cost, near
# face at x = 0 (wrist starts at the origin, above that face).  A starts on the +x side GAP from the face (centre-to-face = A's
# half-extent along x + GAP), y uniform in +-YR, yaw uniform +-0.5 rad.  Goal: A at rest on the block-top centre, yaw = start yaw.
# The pads now collide with the block (block conaffinity |= 1): 4 more sphere-box contacts.
# ---------------------------------------------------------------------------------------------------------------------------
def _block(name, hw, gap):
  class _B(T.GripperCubeStack):
    HW, GAP = hw, gap

    def __init__(self, seed=0):
      super().__init__(seed)
      m = self.model; h = 0.025
      a, b = T._qpos_adr(m, 'cubeA'), T._qpos_adr(m, 'cubeB')
      rng = np.random.default_rng(7000 + seed)
      ya = rng.uniform(-0.5, 0.5); yr = min(0.08, max(hw - 0.03, 0.0)); y = rng.uniform(-yr, yr)
      ext = h * (abs(np.cos(ya)) + abs(np.sin(ya)))
      x0 = np.array(self.x_0, float)
      x0[b:b + 3] = [-self.HW, 0.0, h - 1e-4]; x0[b + 3:b + 7] = [1, 0, 0, 0]
      x0[a:a + 3] = [ext + self.GAP, y, h - 1e-4]; x0[a + 3:a + 7] = T.yaw_quat(ya)
      g = x0.copy(); g[a:a + 3] = [-self.HW, 0.0, 3 * h - 1e-4]
      gb = m.geom('cubeB').id; _platform(m, self.HW); m.geom_conaffinity[gb] |= 1 | 16   # pads (1), A's top corners (16, C tasks)
      _fix_b(m)
      object.__setattr__(self, 'x_0', x0); object.__setattr__(self, 'x_goal', g)
      Q = np.array(T.pose_Q(m, 'cubeA'), float); object.__setattr__(self, 'Q', Q); object.__setattr__(self, 'Qf', 40 * Q)
  _B.__name__ = _B.__qualname__ = name
  r = T.register(_B); globals()[name] = r
  hh = DT.hold(r); globals()[hh.__name__] = hh
  m3 = MT._mass(hh, 'M03', 0.3); globals()[m3.__name__] = m3
  return r
for _nm, _hw, _gap in (('GripperBlock30G1', 0.15, 0.01), ('GripperBlock30G3', 0.15, 0.03), ('GripperBlock30G10', 0.15, 0.10),
                       ('GripperBlock15G1', 0.075, 0.01)):
  _block(_nm, _hw, _gap)


# 19:55: the GripperBlock* tasks above are INVALID for planning: only A's 4 BOTTOM corner spheres collide with the block, so plans tip
# A over and push it 35-42 mm INTO the block's side (scripts/penetration.py).  GripperBlockC*: all 8 of A's corners are collision
# spheres (flush with the faces, contype 4: vs table and block) -> A's convex hull cannot enter the block's face.  28 contacts.
class _FullCorners:
  def __enter__(self):
    self.orig = T._corner_spheres
    def cs(name, h, r, ct, ca=0, bottom_only=False, rgba='0.2 0.2 0.8 0', _o=self.orig):
      if name != 'cubeA':
        return _o(name, h, r, ct, ca, bottom_only, rgba)
      # top corners on their OWN bit 16 (block only): table_contacts strips the table bit (4) from the bottom-corner DROP spheres
      # entirely if any non-DROP geom also uses bit 4, which would cut the bottom corners off from the block (20:05 bug)
      out = _o(name, h, r, ct, ca, False, rgba).split('\n')
      out = [l.replace(f'contype="{ct}"', 'contype="16"') if '+1"' in l.split('name=')[1].split()[0] else l for l in out]
      # 6 face-centre spheres (flush, block only): stop the block's top edge poking into a face between the corners (20:10)
      for i, (ax, sg) in enumerate([(0, 1), (0, -1), (1, 1), (1, -1), (2, 1), (2, -1)]):
        p = [0.0, 0.0, 0.0]; p[ax] = sg * (h[ax] - r)
        out.append(f'      <geom name="{name}_f{i}" type="sphere" size="{r}" pos="{p[0]} {p[1]} {p[2]}" mass="0" contype="16" '
                   f'conaffinity="0" rgba="{rgba}" group="3"/>')
      return '\n'.join(out)
    T._corner_spheres = cs
  def __exit__(self, *a):
    T._corner_spheres = self.orig


def _blockc(name, hw, gap):
  base = globals()[name.replace('BlockC', 'Block')]
  class _C(base):
    def __init__(self, seed=0):
      with _FullCorners():
        super().__init__(seed)
  _C.__name__ = _C.__qualname__ = name
  r = T.register(_C); globals()[name] = r
  hh = DT.hold(r); globals()[hh.__name__] = hh
  m3 = MT._mass(hh, 'M03', 0.3); globals()[m3.__name__] = m3
for _nm in ('GripperBlockC30G1', 'GripperBlockC30G3', 'GripperBlockC30G10', 'GripperBlockC15G1'):
  _blockc(_nm, None, None)


# 20:35 (user: fewer contacts) GripperBlockD*: 19 contacts instead of 30 (C*).  vs C: the 6 face-centre spheres -> ONE inscribed sphere
# (r 25 mm at A's centre, bit 16; touches all 6 face centres, corners covered by the 8 corner spheres); block-table contact removed (the
# block is held by dof damping: gravity sinks it ~1e-5 m/s); only the LOWER pad sphere of each jaw collides with the block (bit 32).
class _InscribedCorners(_FullCorners):
  def __enter__(self):
    self.orig = T._corner_spheres
    def cs(name, h, r, ct, ca=0, bottom_only=False, rgba='0.2 0.2 0.8 0', _o=self.orig):
      if name != 'cubeA':
        return _o(name, h, r, ct, ca, bottom_only, rgba)
      out = _o(name, h, r, ct, ca, False, rgba).split('\n')
      out = [l.replace(f'contype="{ct}"', 'contype="16"') if '+1"' in l.split('name=')[1].split()[0] else l for l in out]
      out.append(f'      <geom name="{name}_in" type="sphere" size="{min(h)}" pos="0 0 0" mass="0" contype="16" conaffinity="0" '
                 f'rgba="{rgba}" group="3"/>')
      return '\n'.join(out)
    T._corner_spheres = cs


def _blockd(name):
  base = globals()[name.replace('BlockD', 'Block')]
  class _D(base):
    def __init__(self, seed=0):
      with _InscribedCorners():
        super().__init__(seed)
      m = self.model; gb = m.geom('cubeB').id
      m.geom_contype[gb] = 0                                   # block-table (TABLE_BIT) contact off
      m.geom_conaffinity[gb] = (int(m.geom_conaffinity[gb]) & ~1) | 32   # pads: only the bit-32 (lower) spheres
      pads = sorted(('pad0', 'pad1', 'padr0', 'padr1'), key=lambda n: m.geom_pos[m.geom(n).id][2])
      for side in (('pad0', 'pad1'), ('padr0', 'padr1')):
        lo = min(side, key=lambda n: m.geom_pos[m.geom(n).id][2]); m.geom_contype[m.geom(lo).id] |= 32
      for n in ('cubeB_c-1-1-1', 'cubeB_c-1+1-1', 'cubeB_c+1-1-1', 'cubeB_c+1+1-1'):   # B's helper spheres: no partner left
        m.geom_contype[m.geom(n).id] = 0
  _D.__name__ = _D.__qualname__ = name
  r = T.register(_D); globals()[name] = r
  hh = DT.hold(r); globals()[hh.__name__] = hh
  m3 = MT._mass(hh, 'M03', 0.3); globals()[m3.__name__] = m3
for _nm in ('GripperBlockD30G1', 'GripperBlockD30G3', 'GripperBlockD30G10', 'GripperBlockD15G1'):
  _blockd(_nm)


# 21:55 the D tasks scored A's yaw (goal = start yaw, weight 1) although the spec given to the user was "yaw ignored" on the big block.
# GripperBlockD*Y0: A's orientation weight 0 (position + at-rest only).  Judge-only re-scoring first; planning on it next.
def _y0(name):
  base = globals()[name]
  class _Y(base):
    def __init__(self, seed=0):
      super().__init__(seed)
      m = self.model; a = T._qpos_adr(m, 'cubeA')
      for attr in ('Q', 'Qf'):
        M_ = np.array(getattr(self, attr), float); M_[a + 3:a + 7, :] = 0; M_[:, a + 3:a + 7] = 0; object.__setattr__(self, attr, M_)
  _Y.__name__ = _Y.__qualname__ = name + 'Y0'
  r = T.register(_Y); globals()[r.__name__] = r
  hh = DT.hold(r); globals()[hh.__name__] = hh
  m3 = MT._mass(hh, 'M03', 0.3); globals()[m3.__name__] = m3
for _nm in ('GripperBlockD30G1', 'GripperBlockD30G3', 'GripperBlockD30G10', 'GripperBlockD15G1'):
  _y0(_nm)


# 23:10 (user: remove nonphysical flings / tunnelling) contact-law variants of the yaw-free block task.  Object contacts = geoms of
# cube A, the block (cubeB) and the table.  scripts/stiff_test.py: on replays of the worst plans, damping ratio 2 caps the cube's peak
# speed at 0.2-0.3 m/s (was 1.7-3.7) and penetration at < 4 mm (was 41-58).
#   E1: solref (0.02, 2) -> damping ratio 2, time constant still floored at 2 dt = 0.1 s (refsafe on)
#   E2: solref (0.02, 2) with refsafe OFF (time constant 0.02 s: stiffer; the SAP contact solve is implicit) + wrist force cap 20 N
# E3 = E2 with HOLD_K=20 / HELD_SEL=20 set on the run line (goal held over the last 1 s).
def _contact(name, base_name, refsafe_off, wrist_cap):
  base = globals()[base_name]
  class _E(base):
    def __init__(self, seed=0):
      super().__init__(seed)
      m = self.model
      for i in range(m.ngeom):
        n = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, i) or ''
        if n.startswith('cubeA') or n in ('cubeB', 'table'):
          m.geom_solref[i] = (0.02, 2.0)
      if refsafe_off:
        m.opt.disableflags |= int(mujoco.mjtDisableBit.mjDSBL_REFSAFE)
      if wrist_cap:
        m.actuator_forcerange[0:3] = [(-wrist_cap, wrist_cap)] * 3
  _E.__name__ = _E.__qualname__ = name
  r = T.register(_E); globals()[name] = r
  hh = DT.hold(r); globals()[hh.__name__] = hh
  m3 = MT._mass(hh, 'M03', 0.3); globals()[m3.__name__] = m3
_contact('GripperBlockE1D30G3Y0', 'GripperBlockD30G3Y0', False, None)
_contact('GripperBlockE2D30G3Y0', 'GripperBlockD30G3Y0', True, 20.0)


# ---------------------------------------------------------------------------------------------------------------------------
# 2026-11-30 01:50 FINE TIME STEP (general fix for the contact launches).  scripts/step_iso.py: a pad pressing a cube that rests on
# the table produces a 1.2-2.2 m/s launch inside ONE 0.05 s step (the exact discrete-time solution, not a convergence failure);
# the same step split in two (dt 0.025) gives 0.01-0.06 m/s.  <Task>F2: DT / 2, HORIZON x 2 (same 4.5 s), and the same
# continuous-time objective: per-step effort R x 1/2, terminal Qf x 2 (the stage pose term already sums over 2x the steps at
# the same Q -- that is the Riemann sum of the same integral with Qf doubled to keep the stage:terminal ratio).  The success
# metric (metric_Q) is unchanged.  Run with HOLD_K=10 / HELD_SEL=10 to keep the 0.25 s hold window.
# ---------------------------------------------------------------------------------------------------------------------------
def fine(name, k=2):
  base = T.TASKS[name]
  class _F(base):
    DT = base.DT / k
    HORIZON = base.HORIZON * k
    def __init__(self, seed=0):
      super().__init__(seed)
      object.__setattr__(self, 'R', np.asarray(self.R, float) / k)
      object.__setattr__(self, 'Qf', np.asarray(self.Qf, float) * k)
  _F.__name__ = _F.__qualname__ = name + f'F{k}'
  r = T.register(_F); globals()[r.__name__] = r
  return r
for _nm in ('GripperBlockD30G3Y0', 'GripperBlockD30G1Y0', 'GripperBlockD15G1Y0'):
  _r = fine(_nm); _h = DT.hold(_r); globals()[_h.__name__] = _h; _m = MT._mass(_h, 'M03', 0.3); globals()[_m.__name__] = _m
_r = fine('GripperCubeLift'); _m = MT._mass(_r, 'M03', 0.3); globals()[_m.__name__] = _m


# ---------------------------------------------------------------------------------------------------------------------------
# 2026-11-30 05:45 CONTACT-CONSISTENT FINE STEP.  MuJoCo/MJX refsafe clamps every solref time constant to >= 2 * timestep, so at
# dt 0.05 every contact (default solref 0.02) runs at tc 0.1 s, but at dt/2 the SAME geoms run at tc 0.05 s (4x stiffer, 2x
# damping rate): fine() / JUDGE_FINE change the contact MODEL, not just the integration step.  tc_floor(m, tc) raises every
# positive solref time constant (geom, pair, joint, dof, equality, tendon, option override) to >= tc.  fine_tc(name, k) =
# fine(name, k) with tc floored at 2 * (base DT): the dt/k rollout is the same contact model integrated k x finer.  At the base
# dt the floor equals refsafe's clamp, so the planning law is unchanged.
# ---------------------------------------------------------------------------------------------------------------------------
def tc_floor(m, tc):
  for nm in ('geom_solref', 'pair_solref', 'jnt_solref', 'dof_solref', 'eq_solref', 'tendon_solref_lim', 'tendon_solref_fri'):
    a = getattr(m, nm, None)
    if a is None or a.size == 0: continue
    pos = a[:, 0] > 0; a[pos, 0] = np.maximum(a[pos, 0], tc)
  if m.opt.o_solref[0] > 0: m.opt.o_solref[0] = max(m.opt.o_solref[0], tc)


def fine_tc(name, k=2):
  base = T.TASKS[name]; tc = 2 * base.DT
  class _F(base):
    DT = base.DT / k
    HORIZON = base.HORIZON * k
    def __init__(self, seed=0):
      super().__init__(seed)
      tc_floor(self.model, tc)
      object.__setattr__(self, 'R', np.asarray(self.R, float) / k)
      object.__setattr__(self, 'Qf', np.asarray(self.Qf, float) * k)
  _F.__name__ = _F.__qualname__ = name + f'F{k}T'
  r = T.register(_F); globals()[r.__name__] = r
  return r


# 2026-11-30 06:00 OVERDAMPED CONTACT LAW (general): every geom's solref damping ratio -> zeta (default 1 = critically damped
# MuJoCo default).  <Task>Z<zeta*10>.  With refsafe tc 0.1 s at dt 0.05 the contacts are soft springs whose modes sit on the motion
# time scale; zeta 2 removes the rebound (E1 replays: peak object speed 0.2-0.3 m/s).
def damp(name, zeta=2.0):
  base = T.TASKS[name]
  class _Z(base):
    def __init__(self, seed=0):
      super().__init__(seed)
      a = self.model.geom_solref; pos = a[:, 0] > 0; a[pos, 1] = zeta
  _Z.__name__ = _Z.__qualname__ = name + f'Z{int(round(zeta * 10))}'
  r = T.register(_Z); globals()[r.__name__] = r
  return r
for _nm in ('GripperCubeLiftH', 'GripperCubeLiftM03H', 'GripperCubeLift', 'GripperCubeLiftM03', 'GripperBlockD30G3Y0H', 'GripperBlockD30G3Y0HM03'):
  damp(_nm, 2.0)
# 2026-11-30 06:40: registered contact-consistent fine lift tasks (tc 0.1 s at dt 0.025 = the dt-0.05 contact model, 2x finer)
fine_tc('GripperCubeLift'); fine_tc('GripperCubeLiftM03')
fine_tc('GripperBlockD30G3Y0H')
fine_tc('GripperBlockD30G3Y0HM03')


# 2026-11-30 09:30 SHORTER HORIZON (user: the horizon is longer than the task needs).  Robust dt-0.025 lift solves (LRF2/LRF2T) reach
# the goal at 0.5-1.3 s of 2.5 s; the block witness finishes (incl. release) by 3.9 s of 4.5 s.  <Task>S<ds>: HORIZON = sec / DT.
def horizon(name, sec):
  base = T.TASKS[name]
  class _S(base):
    HORIZON = int(round(sec / base.DT))
  _S.__name__ = _S.__qualname__ = name + f'S{int(round(sec * 10))}'
  r = T.register(_S); globals()[r.__name__] = r
  return r
for _nm, _s in (('GripperCubeLiftF2', 1.5), ('GripperCubeLiftF2M03', 1.5), ('GripperBlockD30G3Y0F2H', 3.0), ('GripperBlockD30G3Y0F2HM03', 3.0)):
  horizon(_nm, _s)
fine_tc('GripperCubeLiftF2T')   # dt 0.0125 replay of LRF2T plans (gallery)


# 2026-11-30 13:10 SIMPLER ELEVATED PICK-AND-PLACE (user: option 3).  On GripperBlockD30G3Y0 (30 cm block, 3 cm gap, yaw-free):
#   E<cm>: goal <cm> in from the block's near edge (instead of its centre, 15 cm in): lateral travel ~10 cm instead of ~20 cm.
#   L:     block half as tall (top at 25 mm instead of 50 mm).
# Each gets H (held goal) and HM03 (light-A planning model) variants, and F2T / sub-step use as the others.
def _simple(base_name, edge=None, low=False):
  base = T.TASKS[base_name]
  tag = ('L' if low else '') + (f'E{int(round(edge * 100))}' if edge is not None else '')
  class _P(base):
    def __init__(self, seed=0):
      super().__init__(seed)
      m = self.model; a, b = T._qpos_adr(m, 'cubeA'), T._qpos_adr(m, 'cubeB'); h = 0.025
      x0 = np.array(self.x_0, float); g = np.array(self.x_goal, float)
      top = 2 * h
      if low:
        gb = m.geom('cubeB').id; m.geom_size[gb, 2] = h / 2
        m.geom_rbound[gb] = float(np.linalg.norm(m.geom_size[gb]))
        if hasattr(m, 'geom_aabb'): m.geom_aabb[gb, 3:] = m.geom_size[gb]
        x0[b + 2] = h / 2 - 1e-4; top = h
      g[b:b + 7] = x0[b:b + 7]
      if edge is not None: g[a] = -edge
      g[a + 2] = top + h - 1e-4
      object.__setattr__(self, 'x_0', x0); object.__setattr__(self, 'x_goal', g)
  _P.__name__ = _P.__qualname__ = base_name + tag
  r = T.register(_P); globals()[r.__name__] = r
  hh = DT.hold(r); globals()[hh.__name__] = hh
  m3 = MT._mass(hh, 'M03', 0.3); globals()[m3.__name__] = m3
  return r
for _e, _l in ((0.05, False), (None, True), (0.05, True)):
  _simple('GripperBlockD30G3Y0', _e, _l)
for _nm in ('GripperBlockD30G3Y0E5H', 'GripperBlockD30G3Y0E5HM03', 'GripperBlockD30G3Y0LE5H', 'GripperBlockD30G3Y0LE5HM03'):
  fine_tc(_nm)


# 2026-11-30 14:15 NO-PUSH START ("tray" test, user-approved suggestion 1).  Every block variant so far stalls in the push-to-face minimum:
# pushing A toward the goal lowers the cost until the face stops it.  <Task>W: A starts touching the block face (2 mm gap at A's yawed
# extent) and centred in y (the goal's y), so a push toward the goal is blocked by the face and every other push raises the cost: the only
# way down is to grasp and lift.  No new geometry (the face is the tray wall; contact count unchanged).
def _flush(base_name, gap=0.002):
  base = T.TASKS[base_name]
  class _W(base):
    def __init__(self, seed=0):
      super().__init__(seed)
      m = self.model; a = T._qpos_adr(m, 'cubeA'); h = 0.025
      x0 = np.array(self.x_0, float); qw, qz = x0[a + 3], x0[a + 6]
      ya = 2 * np.arctan2(qz, qw); ext = h * (abs(np.cos(ya)) + abs(np.sin(ya)))
      x0[a] = ext + gap; x0[a + 1] = 0.0
      object.__setattr__(self, 'x_0', x0)
  _W.__name__ = _W.__qualname__ = base_name + 'W'
  r = T.register(_W); globals()[r.__name__] = r
  hh = DT.hold(r); globals()[hh.__name__] = hh
  m3 = MT._mass(hh, 'M03', 0.3); globals()[m3.__name__] = m3
  for nm_ in (hh.__name__, m3.__name__): fine_tc(nm_)
  return r
for _nm in ('GripperBlockD30G3Y0', 'GripperBlockD30G3Y0E5', 'GripperBlockD30G3Y0LE5'):
  _flush(_nm)
fine_tc('GripperBlockD30G3Y0LE5WHF2T')   # dt 0.0125 replay (gallery)


# 2026-11-30 15:55 EDGE-HEIGHT SWEEP: block top at TOP m (LE5 = 25 mm works, E5 = 50 mm does not), goal 5 cm in from the edge, no-push start.
def _height(base_name, top, edge=0.05):
  base = T.TASKS[base_name]
  class _K(base):
    def __init__(self, seed=0):
      super().__init__(seed)
      m = self.model; a, b = T._qpos_adr(m, 'cubeA'), T._qpos_adr(m, 'cubeB'); h = 0.025
      gb = m.geom('cubeB').id; m.geom_size[gb, 2] = top / 2
      m.geom_rbound[gb] = float(np.linalg.norm(m.geom_size[gb]))
      if hasattr(m, 'geom_aabb'): m.geom_aabb[gb, 3:] = m.geom_size[gb]
      x0 = np.array(self.x_0, float); g = np.array(self.x_goal, float)
      x0[b + 2] = top / 2 - 1e-4; g[b:b + 7] = x0[b:b + 7]; g[a] = -edge; g[a + 2] = top + h - 1e-4
      object.__setattr__(self, 'x_0', x0); object.__setattr__(self, 'x_goal', g)
  _K.__name__ = _K.__qualname__ = base_name + f'K{int(round(top * 1000))}'
  r = T.register(_K); globals()[r.__name__] = r
  return r
for _top in (0.0375,):
  _k = _height('GripperBlockD30G3Y0', _top)
  _flush(_k.__name__)          # -> <..>K38W, its H / HM03 and their F2T variants
fine_tc('GripperBlockD30G3Y0K38WHF2T')   # dt 0.0125 replay
