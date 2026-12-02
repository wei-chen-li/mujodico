"""Clean Allegro grasp / tool-use family (2026-11-30, handoff_2026-11-30_allegro).

Why: the 11-29 tool results were dominated by artifacts (tools launched at 30-160 m/s, objects sinking through the table,
grasps that only hold under the coarse dt) and by unintended solutions (tools pushed, flicked or dragged).  This family keeps
the AllegroBarLift embodiment (Allegro, palm down, 6-DoF position-servoed wrist; the task where grasping works) and the bar
as the only tool (capsule r 1.5 cm, half length 7 cm, 100 g), with:
  * real table contact: the bar capsule itself collides with the table plane (table_contacts ADD, 2 contacts, valid in every
    orientation); no support spheres (the old bar sank through the table once it rotated off them);
  * a configurable time step (class attribute DT, horizon in seconds T_SEC);
  * targets that only the TOOL can touch (the hand never collides with them): the hand must use the bar;
  * a held-tool end condition on the use tasks: the bar must end 5 cm above its start height and at rest, which it can
    only do in the hand (no pushing the tool, no flicking it away);
  * the at-rest goal of bench_tasks.register (scored bodies at rest at the end).
Tasks (seeds: bar x, y, yaw as AllegroBarLift):
  AllegroCBarLift<k>   lift the bar 8 cm, any orientation, at rest.
  AllegroCBarPush<k>   push a puck (sphere r 2 cm on x/y slides, damped; only the bar touches it) 8 cm along +x, then hold
                       the bar 5 cm up, at rest.
<k> = dt in ms (40, 20).  H variants (held goal) and Heavy100 / Heavy10 planning models (bar mass x100 / x10) are registered.
"""
import os
import numpy as np
import bench_tasks as T
import diag_tasks as DT
import fix_tasks as FT
import tasks_tools_a as TA
import table_contacts as TC

BAR_R, BAR_HL = 0.015, 0.07
TC.ADD.add('cbar')          # the clean bar collides with the table plane through its own capsule
PUCK_R = 0.02               # puck half width (box 4 x 4 x 6 cm, so a bar carried 1-4 cm up hits its face)
PUCK_HZ = 0.03
PUCK_GAP = 0.02             # start gap between the bar side and the puck face
PUCK_DAMP = 0.5             # N s/m on each slide: a puck pushed at 10 cm/s needs 0.05 N
PUSH_DX = 0.08
TOOL_UP = 0.05


def _bar_xml():
  return f"""    <body name="cbar" pos="0 0 {BAR_R}">
      <freejoint name="cbar"/>
      <geom name="cbar" type="capsule" size="{BAR_R}" fromto="0 {-BAR_HL} 0 0 {BAR_HL} 0" mass="0.1" contype="17" conaffinity="0"
            rgba="0.6 0.4 0.2 1" friction="1"/>
    </body>"""


def _puck_xml(p=None):   # body at the origin: the seed's puck position lives in the STATE (slide qpos), because the
  # solver's per-seed update() only swaps x0 / goal / costs, never the model (seed geometry in the model = seed 0's for all)
  return f"""    <body name="puck" pos="0 0 {PUCK_HZ}">
      <joint name="puck_x" type="slide" axis="1 0 0" damping="{PUCK_DAMP}"/>
      <joint name="puck_y" type="slide" axis="0 1 0" damping="{PUCK_DAMP}"/>
      <geom name="puck" type="box" size="{PUCK_R} {PUCK_R} {PUCK_HZ}" mass="0.02" contype="0" conaffinity="16" friction="0.5" rgba="0.2 0.4 0.9 1" condim="1"/>
    </body>"""


class _CBar(T.BenchTask):
  DT = 0.04
  T_SEC = 3.0
  FINGER_KP = 3.0
  LIFT = 0.08

  @classmethod
  def env(cls, extra=''):
    return '\n'.join([TA.table_geom(2 | 8), _bar_xml(), extra])

  def _setup(self, seed, extra_fn=None):
    rng = np.random.default_rng(7300 + seed)
    self.bar_xy = np.array([0.06, 0.0]) + rng.uniform(-0.02, 0.02, 2)
    self.bar_yaw = rng.uniform(-0.3, 0.3)
    extra = extra_fn(self) if extra_fn else ''
    ranges = ((-0.4, 0.4), (-0.4, 0.4), (TA.WRIST_FLOOR, 0.4), (-1.6, 1.6), (-1.6, 1.6), (-3.2, 3.2))
    m = TA.hand_model(self.env(extra), ranges=ranges, timestep=self.DT, finger_kp=self.FINGER_KP)
    nx = m.nq + m.nv; x0 = np.zeros(nx)
    a = T._qpos_adr(m, 'cbar')
    x0[a:a + 3] = [*self.bar_xy, BAR_R - 1e-4]; x0[a + 3:a + 7] = T.yaw_quat(self.bar_yaw)
    w = T._qpos_adr(m, 'wx'); f = T._qpos_adr(m, 'ffj0')
    x0[w:w + 6] = [0.0, -0.05, 0.22, 0, 0, 0]
    self.q_open = TA.pinch_fingers(m, BAR_R, -0.03)
    x0[f:f + 16] = self.q_open
    return m, x0

  def _finish(self, m, x0, g, Q):
    w = T._qpos_adr(m, 'wx')
    u_ref = np.concatenate([x0[w:w + 6], self.q_open])
    R = np.diag([1e-2] * 3 + [1e-3] * 3 + [1e-2] * 16)
    N = int(round(self.T_SEC / self.DT))
    T.BenchTask.__init__(self, model=m, horizon=N, x_0=x0, x_goal=g, Q=Q, Qf=40 * Q, u_ref=u_ref, R=R, contact_smoothing=0.002)

  # --- witness helpers (absolute wrist / finger keyframes) ---------------------------------------
  def _grasp_kf(self):
    Rz = TA.rot_z(self.bar_yaw)
    wg = np.array([*self.bar_xy, BAR_R]) + Rz @ TA.PINCH_OFF
    qs = TA.pinch_fingers(self.model, BAR_R, 0.015)
    return wg, qs, [(0.6, TA._wrist_kf(wg + [0, 0, 0.04], self.bar_yaw)), (1.0, TA._wrist_kf(wg)), (1.5, TA.fingers_dict(qs))]


class AllegroCBarLift(_CBar):
  def __init__(self, seed=0):
    m, x0 = self._setup(seed)
    a = T._qpos_adr(m, 'cbar')
    g = x0.copy(); g[a + 2] += self.LIFT
    Q = T.pose_Q(m, 'cbar', w_rot=0.0)
    self._finish(m, x0, g, Q)

  def witness(self):
    from simtools import keyframes, sim_true
    a = T._qpos_adr(self.model, 'cbar'); wg, qs, kf0 = self._grasp_kf(); d = np.zeros(3)
    for _ in range(4):
      us = keyframes(self, kf0 + [(2.2, TA._wrist_kf(wg + [0, 0, self.LIFT] + d))])
      X = sim_true(self, us); d += self.x_goal[a:a + 3] - X[-1, a:a + 3]
    return us


class AllegroCBarPush(_CBar):
  T_SEC = 4.0

  def __init__(self, seed=0):
    def extra(self_):
      Rz = TA.rot_z(self_.bar_yaw)
      # puck PUCK_GAP beyond the bar's +x side (bar axis along y), centred on the bar
      self_.puck0 = np.array(self_.bar_xy) + (Rz @ np.array([BAR_R + PUCK_R + PUCK_GAP, 0.0, 0.0]))[:2]
      return _puck_xml(self_.puck0)
    m, x0 = self._setup(seed, extra)
    a = T._qpos_adr(m, 'cbar'); px = T._qpos_adr(m, 'puck_x'); py = T._qpos_adr(m, 'puck_y')
    x0[px], x0[py] = self.puck0
    g = x0.copy(); g[px] += PUSH_DX; g[a + 2] = x0[a + 2] + TOOL_UP
    Q = T._diag(m.nq + m.nv, {px: 100.0, py: 100.0, a + 2: 100.0})
    self._finish(m, x0, g, Q)

  def witness(self):
    from simtools import keyframes, sim_true
    wg, qs, kf0 = self._grasp_kf()
    lo = wg + [0, 0, 0.025]
    dx = PUCK_GAP + PUSH_DX + 0.003
    kf = kf0 + [(1.9, TA._wrist_kf(lo)), (3.1, TA._wrist_kf(lo + [dx, 0, 0])),
                (3.6, TA._wrist_kf(lo + [dx, 0, TOOL_UP]))]
    return keyframes(self, kf)


def _variant(base, dt):
  class _V(base):
    DT = dt
    def __init__(self, seed=0):
      super().__init__(seed)
  _V.__name__ = _V.__qualname__ = f'{base.__name__}{int(round(dt * 1000))}'
  return T.register(_V)


for _b in (AllegroCBarLift, AllegroCBarPush):
  for _dt in (0.04, 0.02):
    _v = _variant(_b, _dt)
    globals()[_v.__name__] = _v
    _h = DT.hold(_v)
    globals()[_h.__name__] = _h
    for _k in (100, 10):
      globals()[f'{_h.__name__}Heavy{_k}'] = FT.heavy(_h, _k, ('cbar',))


# 2026-11-30 02:30 GRIP MARGIN planning models: <H task>Mu05 / <H>Heavy100Mu05 / <H>Heavy10Mu05 = every non-table geom's sliding
# friction x 0.5 (robot-bar pairs 1.0 -> 0.5; bar-table becomes the table's 0.6).  PLANNING ONLY (PLAN_MODEL / RAMP_MODEL /
# PLAN_MODEL_REST); the judge keeps the true friction.  A plan that holds with half the friction squeezes with margin.
MU_K = 0.5


def _mu(base, k=MU_K):
  class _M(base):
    def __init__(self, seed=0):
      super().__init__(seed)
      m = self.model
      for g in range(m.ngeom):
        if m.geom(g).name != 'table':
          m.geom_friction[g, 0] *= k
  _M.__name__ = _M.__qualname__ = base.__name__ + f'Mu{int(round(k * 10)):02d}'
  return T.register(_M)


for _nm in ('AllegroCBarLift40H', 'AllegroCBarPush40H', 'AllegroCBarLift20H', 'AllegroCBarPush20H'):
  for _suf in ('', 'Heavy100', 'Heavy10'):
    _c = _mu(T.TASKS[_nm + _suf])
    globals()[_c.__name__] = _c
# same grip-margin planning models for the ORIGINAL tool tasks' lift / held-tool variants (tool_tasks.py)
for _tool in ('AllegroHammer', 'AllegroScrewdriver', 'AllegroSpatulaFlip', 'AllegroPenBoard', 'AllegroBrushSweep', 'AllegroEraserWipe'):
  for _nm in (_tool + 'LiftH', _tool + 'TH'):
    for _suf in ('', 'Heavy100', 'Heavy10'):
      if _nm + _suf in T.TASKS:
        _c = _mu(T.TASKS[_nm + _suf])
        globals()[_c.__name__] = _c


# 2026-11-30 03:05 BACKSTOP bar (AllegroBBarLift<k> / AllegroBBarPush<k>): the old AllegroBarLift support -- 4 spheres (r 4 mm)
# under the bar, protruding 1 mm below the capsule, are what the bar rests on -- PLUS the capsule colliding with the table (only
# engages if the bar tilts off its spheres: the old bar then sank through the table).  Tests whether the clean bar's
# capsule-on-plane support (2 contacts at the ends) is what hurt discovery (CL_* 2/40 vs ABRFS on the old bar 8/10).
_RS = 0.004
TC.ADD.add('bbar')


def _bbar_xml():
  c = 0.007
  sup = '\n'.join(f'      <geom name="bbar_s{i}" type="sphere" size="{_RS}" pos="{sx * c} {sy * 0.05} {-BAR_R + _RS - 0.001}" mass="0" '
                  f'contype="2" conaffinity="0" group="3"/>' for i, (sx, sy) in enumerate(((1, 1), (-1, 1), (1, -1), (-1, -1))))
  return f"""    <body name="cbar" pos="0 0 {BAR_R}">
      <freejoint name="cbar"/>
      <geom name="bbar" type="capsule" size="{BAR_R}" fromto="0 {-BAR_HL} 0 0 {BAR_HL} 0" mass="0.1" contype="17" conaffinity="0"
            rgba="0.6 0.4 0.2 1" friction="1"/>
{sup}
    </body>"""


class _BBarMixin:
  @classmethod
  def env(cls, extra=''):
    return '\n'.join([TA.table_geom(2 | 8), _bbar_xml(), extra])


class AllegroBBarLift(_BBarMixin, AllegroCBarLift):
  def __init__(self, seed=0):
    super().__init__(seed)
    a = T._qpos_adr(self.model, 'cbar'); x0 = np.array(self.x_0, float); g = np.array(self.x_goal, float)
    x0[a + 2] += 0.001; g[a + 2] += 0.001
    object.__setattr__(self, 'x_0', x0); object.__setattr__(self, 'x_goal', g)


class AllegroBBarPush(_BBarMixin, AllegroCBarPush):
  def __init__(self, seed=0):
    super().__init__(seed)
    a = T._qpos_adr(self.model, 'cbar'); x0 = np.array(self.x_0, float); g = np.array(self.x_goal, float)
    x0[a + 2] += 0.001; g[a + 2] += 0.001
    object.__setattr__(self, 'x_0', x0); object.__setattr__(self, 'x_goal', g)


for _b in (AllegroBBarLift, AllegroBBarPush):
  _v = _variant(_b, 0.04)
  globals()[_v.__name__] = _v
  _h = DT.hold(_v)
  globals()[_h.__name__] = _h
  for _k in (100, 10):
    globals()[f'{_h.__name__}Heavy{_k}'] = FT.heavy(_h, _k, ('cbar',))
# 05:20 dt 0.02 backstop bar (plan at a step that resolves the servo dynamics: kp 400 / kv 40 time constant 0.1 s = 5 steps)
for _b in (AllegroBBarLift, AllegroBBarPush):
  _v = _variant(_b, 0.02)
  globals()[_v.__name__] = _v
  _h = DT.hold(_v)
  globals()[_h.__name__] = _h
  for _k in (100, 10):
    globals()[f'{_h.__name__}Heavy{_k}'] = FT.heavy(_h, _k, ('cbar',))
# 05:50 dt 0.02 versions of the ORIGINAL tool LIFT tasks (tool_tasks.py <Tool>Lift: 75 steps at 0.04 -> 150 at 0.02)
for _tool, _tb in (('AllegroScrewdriver', 'sdriver'), ('AllegroSpatulaFlip', 'spatula'), ('AllegroBrushSweep', 'brush')):
  _base = T.TASKS[_tool + 'Lift']
  _attrs = {'DT': 0.02, 'HORIZON': 150}
  def __init__(self, seed=0, _b=_base):
    super(type(self).__mro__[1] if False else _b, self).__init__(seed) if False else _b.__init__(self, seed)
  _V = type(_tool + 'Lift20', (_base,), dict(_attrs, __init__=__init__))
  T.register(_V); globals()[_V.__name__] = _V
  _h = DT.hold(_V); globals()[_h.__name__] = _h
  for _k in (100, 10):
    globals()[f'{_h.__name__}Heavy{_k}'] = FT.heavy(_h, _k, (_tb,))
# 06:05 grip-margin planning models for the backstop bar
for _nm in ('AllegroBBarLift40H', 'AllegroBBarPush40H'):
  for _suf in ('', 'Heavy100', 'Heavy10'):
    _c = _mu(T.TASKS[_nm + _suf]); globals()[_c.__name__] = _c
# 07:05 dt 0.02 versions of the ORIGINAL held-tool USE tasks (tool_tasks.py <Tool>T: original goal + tool held 5 cm up at rest)
for _tool, _tb in (('AllegroPenBoard', 'pen'), ('AllegroBrushSweep', 'brush')):
  _base = T.TASKS[_tool + 'T']
  def __init__(self, seed=0, _b=_base):
    _b.__init__(self, seed)
  _V = type(_tool + 'T20', (_base,), {'DT': 0.02, 'HORIZON': _base.HORIZON * 2, '__init__': __init__})
  T.register(_V); globals()[_V.__name__] = _V
  _h = DT.hold(_V); globals()[_h.__name__] = _h
  for _k in (100, 10):
    globals()[f'{_h.__name__}Heavy{_k}'] = FT.heavy(_h, _k, (_tb,))


# 2026-11-30 09:30 BAR TO SHELF (pick, carry, place; handoff_2026-11-30b_allegro): a fixed shelf (box 12 x 20 cm, top at 4 cm, centre
# x 0.18, y 0 -- the same for every seed: seed variation stays in the state) next to the bar; goal = the bar resting on the shelf
# top centre (any yaw), at rest.  Sliding the bar on the table cannot reach it.  The shelf collides with the bar capsule (bit 16),
# the bar's support spheres (bit 2) and the fingertip spheres (bit 8), like the table.
SHELF_C, SHELF_H = (0.22, 0.0), (0.06, 0.10, 0.02)


def _shelf_xml():
  return (f'    <geom name="shelf" type="box" size="{SHELF_H[0]} {SHELF_H[1]} {SHELF_H[2]}" pos="{SHELF_C[0]} {SHELF_C[1]} {SHELF_H[2]}" '
          f'rgba="0.45 0.5 0.6 1" contype="0" conaffinity="{2 | 8 | 16}" friction="0.6"/>')


class AllegroBBarShelf(_BBarMixin, AllegroCBarLift):
  T_SEC = 4.0

  @classmethod
  def env(cls, extra=''):
    return '\n'.join([TA.table_geom(2 | 8), _bbar_xml(), _shelf_xml(), extra])

  def __init__(self, seed=0):
    super().__init__(seed)
    m = self.model; a = T._qpos_adr(m, 'cbar')
    x0 = np.array(self.x_0, float); x0[a + 2] += 0.001
    g = x0.copy(); g[a:a + 3] = [SHELF_C[0], SHELF_C[1], 2 * SHELF_H[2] + BAR_R]
    Q = T.pose_Q(m, 'cbar', w_rot=0.0)
    for k, v in (('x_0', x0), ('x_goal', g), ('Q', Q), ('Qf', 40 * Q)):
      object.__setattr__(self, k, v)

  def witness(self):
    from simtools import keyframes
    from simtools import sim_true
    a = T._qpos_adr(self.model, 'cbar'); wg, qs, kf0 = self._grasp_kf()
    top = 2 * SHELF_H[2]; up = wg + [0, 0, top + 0.03]; d = np.zeros(3)
    for _ in range(3):   # re-aim the placement by the measured final bar position error
      dst = np.array([SHELF_C[0], SHELF_C[1], 0.0]) - np.array([*self.bar_xy, 0.0]) + up + [d[0], d[1], 0]
      kf = kf0 + [(2.0, TA._wrist_kf(up)), (2.8, TA._wrist_kf(dst)), (3.2, TA._wrist_kf(dst - [0, 0, 0.026])),
                  (3.5, TA.fingers_dict(self.q_open)), (3.9, TA._wrist_kf(dst + [0, 0, 0.03]))]
      us = keyframes(self, kf); X = sim_true(self, us); d += self.x_goal[a:a + 3] - X[-1, a:a + 3]
    return us


for _dt in (0.04, 0.02):
  _v = _variant(AllegroBBarShelf, _dt); globals()[_v.__name__] = _v
  _h = DT.hold(_v); globals()[_h.__name__] = _h
  for _k in (100, 10):
    globals()[f'{_h.__name__}Heavy{_k}'] = FT.heavy(_h, _k, ('cbar',))
# 09:45 dt-0.02 held-tool USE variants for the other original tools (<Tool>T20H, horizon x2)
for _tool, _tb in (('AllegroSpatulaFlip', 'spatula'), ('AllegroHammer', 'hammer'), ('AllegroScrewdriver', 'sdriver'), ('AllegroEraserWipe', 'eraser')):
  _base = T.TASKS[_tool + 'T']
  def __init__(self, seed=0, _b=_base):
    _b.__init__(self, seed)
  _V = type(_tool + 'T20', (_base,), {'DT': 0.02, 'HORIZON': _base.HORIZON * 2, '__init__': __init__})
  T.register(_V); globals()[_V.__name__] = _V
  _h = DT.hold(_V); globals()[_h.__name__] = _h
  for _k in (100, 10):
    globals()[f'{_h.__name__}Heavy{_k}'] = FT.heavy(_h, _k, (_tb,))


# 11:35 TALL CLOSE SHELF, z-dominant (AllegroBBarShelfT<k>): the shelf of AllegroBBarShelf pushed into a push basin (xy error = 94%
# of the start cost).  Here: shelf top 8 cm, near edge at x 0.14 (2.4 cm past the bar's farthest reach), centre x 0.19; goal xy
# weight 25 (success = bar centre within ~2 cm of the shelf centre in xy), z weight 100.  Ideal push into the shelf face now removes
# ~32% of the start cost (was ~77%).
SHELFT_C, SHELFT_H = (0.19, 0.0), (0.05, 0.10, 0.04)


def _shelft_xml():
  return (f'    <geom name="shelf" type="box" size="{SHELFT_H[0]} {SHELFT_H[1]} {SHELFT_H[2]}" pos="{SHELFT_C[0]} {SHELFT_C[1]} {SHELFT_H[2]}" '
          f'rgba="0.45 0.5 0.6 1" contype="0" conaffinity="{2 | 8 | 16}" friction="0.6"/>')


class AllegroBBarShelfT(_BBarMixin, AllegroCBarLift):
  T_SEC = 4.0

  @classmethod
  def env(cls, extra=''):
    return '\n'.join([TA.table_geom(2 | 8), _bbar_xml(), _shelft_xml(), extra])

  def __init__(self, seed=0):
    super().__init__(seed)
    m = self.model; a = T._qpos_adr(m, 'cbar')
    x0 = np.array(self.x_0, float); x0[a + 2] += 0.001
    g = x0.copy(); g[a:a + 3] = [SHELFT_C[0], SHELFT_C[1], 2 * SHELFT_H[2] + BAR_R]
    Q = T.pose_Q(m, 'cbar', w_rot=0.0); Q[a, a] = Q[a + 1, a + 1] = 25.0
    for k, v in (('x_0', x0), ('x_goal', g), ('Q', Q), ('Qf', 40 * Q)):
      object.__setattr__(self, k, v)

  def witness(self):
    from simtools import keyframes, sim_true
    a = T._qpos_adr(self.model, 'cbar'); wg, qs, kf0 = self._grasp_kf()
    top = 2 * SHELFT_H[2]; up = wg + [0, 0, top + 0.03]; d = np.zeros(3)
    for _ in range(3):
      dst = np.array([SHELFT_C[0], SHELFT_C[1], 0.0]) - np.array([*self.bar_xy, 0.0]) + up + [d[0], d[1], 0]
      kf = kf0 + [(2.0, TA._wrist_kf(up)), (2.8, TA._wrist_kf(dst)), (3.2, TA._wrist_kf(dst - [0, 0, 0.026])),
                  (3.5, TA.fingers_dict(self.q_open)), (3.9, TA._wrist_kf(dst + [0, 0, 0.03]))]
      us = keyframes(self, kf); X = sim_true(self, us); d += self.x_goal[a:a + 3] - X[-1, a:a + 3]
    return us


for _dt in (0.04, 0.02):
  _v = _variant(AllegroBBarShelfT, _dt); globals()[_v.__name__] = _v
  _h = DT.hold(_v); globals()[_h.__name__] = _h
  for _k in (100, 10):
    globals()[f'{_h.__name__}Heavy{_k}'] = FT.heavy(_h, _k, ('cbar',))


# 13:10 (user: the spatula-flip plan pivots the toast THROUGH the table) -- the toast collides with the table only through 3 mid-plane
# spheres (r 8 mm); its 8 x 8 x 1.6 cm slab has no collision, so a fast flip sinks its corners up to 28 mm into the table.
# <...>SolidToast variants: the toast slab ('toast' box) also collides with the table plane (TABLE_BIT, 4 plane-box contacts with
# true distances).  Done after compile on the model arrays (the solver reads contype/conaffinity when it is built).
def _solid_toast(base):
  class _S(base):
    def __init__(self, seed=0):
      # 13:55 fix: the post-compile edit of geom_contype was silently ignored (no MuJoCo or true-law contact; SPSTK* runs
      # sank 25 mm) -> add the slab to table_contacts.ADD while the base model compiles, like every other solid object.
      had = 'toast' in TC.ADD; TC.ADD.add('toast')
      try:
        super().__init__(seed)
      finally:
        if not had: TC.ADD.discard('toast')
      assert self.model.geom_contype[self.model.geom('toast').id] & TC.TABLE_BIT
  _S.__name__ = _S.__qualname__ = base.__name__.replace('SpatulaFlip', 'SpatulaFlipSS')
  return T.register(_S)


for _nm in ('AllegroSpatulaFlip', 'AllegroSpatulaFlipT20', 'AllegroSpatulaFlipT20H', 'AllegroSpatulaFlipT20HHeavy100', 'AllegroSpatulaFlipT20HHeavy10'):
  _c = _solid_toast(T.TASKS[_nm]); globals()[_c.__name__] = _c


# 2026-11-30 16:xx (framework test 4: discovery by relaxing a PHYSICAL constraint, no cost term).  Obstacle continuation for the tall
# shelf: plan first with the shelf passable (Ghost: no collision), ramp through soft shelves (contact time constant 0.5 s, 0.1 s), then
# the true shelf.  Built at XML level (post-compile collision edits are ignored, 13:55).  Use with tool_fast.sh's model ramp:
#   PLAN_MODEL=AllegroBBarShelfT20HGhostHeavy100 RAMP_MODEL=AllegroBBarShelfT20HSoft50Heavy10,AllegroBBarShelfT20HSoft10Heavy10
_SHELF_ATTR = f'contype="0" conaffinity="{2 | 8 | 16}" friction="0.6"/>'


def _shelf_mod(base, tag, repl):
  class _G(base):
    @classmethod
    def env(cls, extra=''):
      x = super().env(extra)
      assert _SHELF_ATTR in x, 'shelf xml changed'
      return x.replace(_SHELF_ATTR, repl)
  _G.__name__ = _G.__qualname__ = base.__name__ + tag
  return T.register(_G)


_hs = T.TASKS['AllegroBBarShelfT20H']
# 19:00 fix: the model ramp needs the SAME contact candidates in every stage (assert w.size == nu + ncf), so the ghost shelf keeps its
# collision bits and is moved 1 m below the table instead (candidates exist, never active).
_SHELF_POS = f'pos="{SHELFT_C[0]} {SHELFT_C[1]} {SHELFT_H[2]}"'


def _ghost_mod(base):
  class _G(base):
    @classmethod
    def env(cls, extra=''):
      x = super().env(extra)
      assert _SHELF_POS in x, 'shelf xml changed'
      return x.replace(_SHELF_POS, f'pos="{SHELFT_C[0]} {SHELFT_C[1]} -1.0"')
  _G.__name__ = _G.__qualname__ = base.__name__ + 'Ghost'
  return T.register(_G)


_g = _ghost_mod(_hs); globals()[_g.__name__] = _g
globals()[_g.__name__ + 'Heavy100'] = FT.heavy(_g, 100, ('cbar',))
for _tc, _tg in ((0.5, 'Soft50'), (0.1, 'Soft10')):
  _s = _shelf_mod(_hs, _tg, f'contype="0" conaffinity="{2 | 8 | 16}" friction="0.6" solref="{_tc} 1"/>'); globals()[_s.__name__] = _s
  globals()[_s.__name__ + 'Heavy10'] = FT.heavy(_s, 10, ('cbar',))


# 2026-11-30 16:40 (user: "fix the held-tool end condition so it can't be gamed").  Two layers:
#  1. HELD_TOOL declares which body must end HELD; lfddp_v_dump_rs.py HGUARD=1 then requires ZERO support force on it from every
#     non-robot body over the end window (held_check.py).  Gamed cases it rejects: eraser knocked over (0.056 N from the table),
#     screwdriver dropped (0.12 N), pen s8 held steeply with its tip ON THE TABLE (1.2 N); genuine: pen s4, bar lift 0.0000 N.
#  2. <task>A variants: the held tool's goal ATTITUDE = its start attitude (quaternion weight 0.5 in Q / metric_Q, x40 in Qf), so tipping
#     no longer lowers the cost (a 90-deg tip costs 0.25 = the whole 5-cm height term; tolerance ~16 deg at the 0.01 success threshold).
AllegroCBarLift.HELD_TOOL = 'cbar'
AllegroCBarPush.HELD_TOOL = 'cbar'
AllegroBBarShelf.HELD_TOOL = None    # the bar must REST on the shelf
AllegroBBarShelfT.HELD_TOOL = None


def _attitude(base, tool, w=0.5):
  class _A(base):
    def __init__(self, seed=0):
      super().__init__(seed)
      m = self.model; a = T._qpos_adr(m, tool)
      g = np.array(self.x_goal, float, copy=True); g[a + 3:a + 7] = np.asarray(self.x_0)[a + 3:a + 7]
      Q = np.array(self.Q, float, copy=True); Qf = np.array(self.Qf, float, copy=True)
      MQ = np.array(getattr(self, 'metric_Q', self.Q), float, copy=True)
      for i in range(4):
        Q[a + 3 + i, a + 3 + i] = w; Qf[a + 3 + i, a + 3 + i] = 40 * w; MQ[a + 3 + i, a + 3 + i] = w
      for k, v in (('x_goal', g), ('Q', Q), ('Qf', Qf), ('metric_Q', MQ)):
        object.__setattr__(self, k, v)
  _A.__name__ = _A.__qualname__ = base.__name__ + 'A'
  return T.register(_A)


for _nm, _tb in (('AllegroPenBoardT20H', 'pen'), ('AllegroBrushSweepT20H', 'brush'), ('AllegroSpatulaFlipSST20H', 'spatula'),
                 ('AllegroHammerT20H', 'hammer'), ('AllegroScrewdriverT20H', 'sdriver'), ('AllegroEraserWipeT20H', 'eraser')):
  _a = _attitude(T.TASKS[_nm], _tb); globals()[_a.__name__] = _a
  for _k in (100, 10):
    globals()[f'{_a.__name__}Heavy{_k}'] = FT.heavy(_a, _k, (_tb,))
# 20:45 shelf-edge stall diagnosis: the SHGH plans lift the bar above the shelf top but the fingers hang below the bar and touch the
# shelf's FRONT FACE.  ...NF = the shelf collides with the bar (bits 2, 16) but NOT with the fingertips (bit 8): causal test.
_nf = _shelf_mod(_hs, 'NF', f'contype="0" conaffinity="{2 | 16}" friction="0.6"/>'); globals()[_nf.__name__] = _nf
for _k in (100, 10):
  globals()[f'{_nf.__name__}Heavy{_k}'] = FT.heavy(_nf, _k, ('cbar',))
# 21:20 shelf-edge stall, weighting test (user): near the shelf the remaining error is xy (bar 6 cm short: 25 * 0.06^2 = 0.09) and its
# pull is weak against the hold / at-rest terms.  ...W = PLANNING weight on the bar's xy raised 25 -> 100 (= z; Qf x40); the SUCCESS
# metric (metric_Q) is unchanged (xy 25), so solves stay comparable.
def _shelf_w(base, wxy=100.0):
  class _W(base):
    def __init__(self, seed=0):
      super().__init__(seed)
      m = self.model; a = T._qpos_adr(m, 'cbar')
      MQ = np.array(getattr(self, 'metric_Q', self.Q), float, copy=True)
      Q = np.array(self.Q, float, copy=True); Qf = np.array(self.Qf, float, copy=True)
      Q[a, a] = Q[a + 1, a + 1] = wxy; Qf[a, a] = Qf[a + 1, a + 1] = 40 * wxy
      for k, v in (('metric_Q', MQ), ('Q', Q), ('Qf', Qf)):
        object.__setattr__(self, k, v)
  _W.__name__ = _W.__qualname__ = base.__name__ + 'W'
  return T.register(_W)


_w = _shelf_w(_hs); globals()[_w.__name__] = _w
for _k in (100, 10):
  globals()[f'{_w.__name__}Heavy{_k}'] = FT.heavy(_w, _k, ('cbar',))
# 22:15 shelf-edge stall CAUSE: every stalled plan holds the bar TILTED 11-50 deg; its lowest point (27-70 mm) is below the 80-mm shelf
# top even with the centre at the 95-mm goal height, so the bar's lower end hits the shelf face.  The goal scores the centre only (w_rot
# 0): nothing rewards levelling.  ...L = PLANNING cost adds the bar's start (flat) attitude, quaternion weight 5 (Qf x40); success
# metric unchanged.
def _shelf_level(base, wq=5.0):
  class _L(base):
    def __init__(self, seed=0):
      super().__init__(seed)
      m = self.model; a = T._qpos_adr(m, 'cbar')
      MQ = np.array(getattr(self, 'metric_Q', self.Q), float, copy=True)
      g = np.array(self.x_goal, float, copy=True); g[a + 3:a + 7] = np.asarray(self.x_0)[a + 3:a + 7]
      Q = np.array(self.Q, float, copy=True); Qf = np.array(self.Qf, float, copy=True)
      for i in range(4):
        Q[a + 3 + i, a + 3 + i] = wq; Qf[a + 3 + i, a + 3 + i] = 40 * wq
      for k, v in (('metric_Q', MQ), ('x_goal', g), ('Q', Q), ('Qf', Qf)):
        object.__setattr__(self, k, v)
  _L.__name__ = _L.__qualname__ = base.__name__ + 'L'
  return T.register(_L)


_l = _shelf_level(_hs); globals()[_l.__name__] = _l
for _k in (100, 10):
  globals()[f'{_l.__name__}Heavy{_k}'] = FT.heavy(_l, _k, ('cbar',))
# 22:55 SHLG (levelling from scratch) levels the bar (s0 0 deg, s5 2 deg; lowest point 80-81 mm = on the shelf top) but stops 5-6 cm short
# of the centre (xy term 25 * 0.06^2 = 0.09).  ...LW = levelling + planning xy weight 100 (success metric unchanged).
_lw = _shelf_w(_l); globals()[_lw.__name__] = _lw
for _k in (100, 10):
  globals()[f'{_lw.__name__}Heavy{_k}'] = FT.heavy(_lw, _k, ('cbar',))
# 23:30 (user: option 1) PLACED condition for the shelf tasks: the bar must END resting on the shelf with the hand OFF it
# (lfddp_v_dump_rs.py PGUARD=1: robot -> bar contact force over the end window <= 0.02 N).  A bar cradled from below at the shelf edge
# fails, however close to the goal pose.
AllegroBBarShelf.PLACED_OBJ = 'cbar'
AllegroBBarShelfT.PLACED_OBJ = 'cbar'
