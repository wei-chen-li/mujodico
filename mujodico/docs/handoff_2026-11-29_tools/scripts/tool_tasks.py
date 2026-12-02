"""Allegro tool-task variants for the bar-recipe transfer test (2026-11-29 evening; handoff_2026-11-29_tools).

Question: do the AllegroBarLift insights (ABRFS = held goal + held selection + heavy-tool mass ramp x100 -> x10 -> true in the
first exploration + servo-slack deadband + servo-force effort FEFF) transfer to the six original Allegro bench tasks?

Variants (all registered in bench_tasks.TASKS; imported by handoff_2026-11-25_mech/scripts/plfv_dump.py):
  <Tool>H             original task, held goal (clock joint; diag_tasks.hold)                     -- full task
  <Tool>HHeavy100/10  planning models: the TOOL body's mass + inertia x100 / x10 (other bodies untouched)
  <Tool>Lift          diagnostic: same scene and start, goal = the tool lifted 8 cm (same xy, any orientation, at rest),
                      exactly the AllegroBarLift cost (pose_Q w_pos 100, w_rot 0, Qf 40 Q), 75 steps.  Tests whether
                      grasp-and-lift discovery transfers from the bar to the tool geometries, separately from tool USE.
  <Tool>LiftH, <Tool>LiftHHeavy100/10 as above.
tasks_tools_b builds its scene with its own allegro_tool_scene, which fix_tasks' hand_scene clock hook does not reach: hooked
here the same way."""
import numpy as np
import bench_tasks as T
import diag_tasks as DT
import fix_tasks as FT
import tasks_tools_a as TA
import tasks_tools_b as TB

TOOLS = {'AllegroHammer': 'hammer', 'AllegroScrewdriver': 'sdriver', 'AllegroSpatulaFlip': 'spatula',
         'AllegroPenBoard': 'pen', 'AllegroBrushSweep': 'brush', 'AllegroEraserWipe': 'eraser'}

_orig_tool_scene = TB.allegro_tool_scene


def _tool_scene(env_world, **kw):
  xml = _orig_tool_scene(env_world, **kw)
  if DT._CLOCK[0] > 0 and 'name="clock"' not in xml:
    i = xml.rindex('  </worldbody>')
    xml = xml[:i] + DT.CLOCK_XML + xml[i:]
  return xml


TB.allegro_tool_scene = _tool_scene


def _lift(base, tool, lift=0.08, horizon=75):
  class _L(base):
    HORIZON = horizon
    LIFT = lift

    def __init__(self, seed=0):
      super().__init__(seed)
      m = self.model
      a = T._qpos_adr(m, tool)
      g = np.array(self.x_0, float, copy=True)
      g[a + 2] += self.LIFT
      Q = T.pose_Q(m, tool, w_pos=100.0, w_rot=0.0)
      for k, v in (('x_goal', g), ('Q', Q), ('Qf', 40 * Q), ('metric_Q', Q.copy())):
        object.__setattr__(self, k, v)
  _L.__name__ = _L.__qualname__ = base.__name__ + 'Lift'
  _L.__doc__ = f'{base.__name__} scene; goal: {tool} lifted {lift * 100:.0f} cm, at rest, any orientation ({horizon} steps).'
  return T.register(_L)


for _name, _tool in TOOLS.items():
  _b = T.TASKS[_name]
  _h = DT.hold(_b)
  globals()[_h.__name__] = _h
  for _k in (100, 10):
    globals()[f'{_h.__name__}Heavy{_k}'] = FT.heavy(_h, _k, (_tool,))
  _l = _lift(_b, _tool)
  globals()[_l.__name__] = _l
  _lh = DT.hold(_l)
  globals()[_lh.__name__] = _lh
  for _k in (100, 10):
    globals()[f'{_lh.__name__}Heavy{_k}'] = FT.heavy(_lh, _k, (_tool,))


# 2026-11-29 night (user): HELD-TOOL condition, <Tool>T (+ H, Heavy100/10): the original goal PLUS the tool held in the air at
# the end -- tool z = start z + TOOL_UP (5 cm), weight 100 (as the lift tasks), and at rest (the at-rest goal adds the tool's
# velocities once its z is scored).  A tool can only rest in the air if the hand holds it, so this rules out tools pushed along,
# flicked away or left on the table, without a contact / reach term.  Success metric = original metric + this term (< 0.01).
TOOL_UP = 0.05


def _toolheld(base, tool):
  class _T(base):
    def __init__(self, seed=0):
      super().__init__(seed)
      m = self.model; a = T._qpos_adr(m, tool)
      g = np.array(self.x_goal, float, copy=True); g[a + 2] = float(self.x_0[a + 2]) + TOOL_UP
      Q = np.array(self.Q, float, copy=True); Q[a + 2, a + 2] = 100.0
      MQ = np.array(getattr(self, 'metric_Q', self.Q), float, copy=True); MQ[a + 2, a + 2] = 100.0
      for k, v in (('x_goal', g), ('Q', Q), ('Qf', 40 * Q), ('metric_Q', MQ)):
        object.__setattr__(self, k, v)
  _T.__name__ = _T.__qualname__ = base.__name__ + 'T'
  _T.HELD_TOOL = tool   # 2026-11-30: lfddp_v_dump_rs.py HGUARD=1 checks "held" physically (no support force from non-robot bodies)
  _T.__doc__ = f'{base.__name__} + the {tool} held {TOOL_UP * 100:.0f} cm above its start height, at rest, at the end.'
  return T.register(_T)


for _name, _tool in TOOLS.items():
  _t = _toolheld(T.TASKS[_name], _tool)
  globals()[_t.__name__] = _t
  _th = DT.hold(_t)
  globals()[_th.__name__] = _th
  for _k in (100, 10):
    globals()[f'{_th.__name__}Heavy{_k}'] = FT.heavy(_th, _k, (_tool,))


# 2026-11-30: clean bar-tool family (handoff_2026-11-30_allegro/scripts/clean_tasks.py) registered for the drivers
import sys as _sys, os as _os
_sys.path.insert(0, _os.path.join(_os.path.dirname(_os.path.abspath(__file__)), '..', '..', 'handoff_2026-11-30_allegro', 'scripts'))
try:
  import clean_tasks  # noqa
except Exception as _e:   # never break other sessions' runs
  print('tool_tasks: clean_tasks not registered:', repr(_e))
