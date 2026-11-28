"""Process-local patch: contact-graph REACH term in the planning stage cost (2026-11-24, PACE session).

Why: from a far start the smoothed contact law gives no (or a repulsive) cost gradient toward a grasp
(handoff_2026-11-23_bench §5.7): forces are push-only and vanish with distance, and the cost scores only
the objects.  This adds, to the stage cost of BOTH PLF-V stages (lifted IP and LFDDP read
trans.stage_cost), an attraction of the robot to the objects it must move:

    l_reach(x) = w * sum_{g in R} min_{b in O(g)} || p_g(q) - c_b(q) ||^2

R = robot geoms (bodies driven by non-free joints) that have a contact pair (MJX's static contact list)
with an object; O(g) = the "handles" g can touch: free bodies that are scored by Q, or (tool use) that
have a contact pair with a scored body.  p_g = geom centre, c_b = body COM (forward kinematics only).
Nothing task-specific: R and O come from the contact list and Q.  Summing over geoms (not soft-min)
pulls every pad/fingertip toward the object centre, which favours enclosing it.
Weight w from env REACH_W (stage cost only; terminal untouched; the true-law success judge is unaffected).
Use with IPPAS_EXPORT='' (the export cache does not see this patch).
"""
import os
import numpy as np
import jax
import jax.numpy as jp
import mujoco
from mujodico import mjx

INFO = {}


def _robot_bodies(m):
  """Bodies whose kinematic chain to the world contains an ACTUATED joint (and no free joint)."""
  act = {int(m.actuator_trnid[a, 0]) for a in range(m.nu) if m.actuator_trntype[a] == mujoco.mjtTrn.mjTRN_JOINT}
  out = set()
  for b in range(1, m.nbody):
    c = b; has_free = False; has_act = False
    while c > 0:
      for j in range(m.body_jntadr[c], m.body_jntadr[c] + m.body_jntnum[c]):
        if m.jnt_type[j] == mujoco.mjtJoint.mjJNT_FREE:
          has_free = True
        elif j in act:
          has_act = True
      c = m.body_parentid[c]
    if has_act and not has_free:
      out.add(b)
  return out


def _free_root(m, b):
  while b > 0:
    for j in range(m.body_jntadr[b], m.body_jntadr[b] + m.body_jntnum[b]):
      if m.jnt_type[j] == mujoco.mjtJoint.mjJNT_FREE:
        return b
    b = m.body_parentid[b]
  return None


def _scored_bodies(m, Q):
  dq = np.diag(np.asarray(Q))[:m.nq]
  out = set()
  for j in range(m.njnt):
    a = m.jnt_qposadr[j]; n = {0: 7, 1: 4, 2: 1, 3: 1}[int(m.jnt_type[j])]
    if np.any(dq[a:a + n] > 0):
      out.add(int(m.jnt_bodyid[j]))
  return out


def reach_spec(task):
  """(robot geom ids, list of handle body ids per robot geom) from the contact list and Q."""
  m = task.model
  mm = mjx.put_model(m, impl='jax')
  d = jax.jit(mjx.fwd_position)(mm, mjx.make_data(mm, impl='jax'))
  pairs = np.asarray(d._impl.contact.geom)
  robot = _robot_bodies(m)
  scored = _scored_bodies(m, task.Q)
  gb = m.geom_bodyid
  # contact graph between free-root objects and scored bodies
  def obj(g):
    return _free_root(m, int(gb[g]))
  touches_scored = set()
  for g1, g2 in pairs:
    o1, o2 = obj(g1), obj(g2)
    s1 = int(gb[g1]) in scored or (o1 is not None and o1 in scored)
    s2 = int(gb[g2]) in scored or (o2 is not None and o2 in scored)
    if o1 is not None and s2 and int(gb[g1]) not in robot:
      touches_scored.add(o1)
    if o2 is not None and s1 and int(gb[g2]) not in robot:
      touches_scored.add(o2)
  handles = {}
  for g1, g2 in pairs:
    for gr, go in ((g1, g2), (g2, g1)):
      if int(gb[gr]) in robot:
        o = obj(go)
        if o is not None and (o in scored or o in touches_scored):
          handles.setdefault(int(gr), set()).add(o)
  geoms = sorted(handles)
  hb = [sorted(handles[g]) for g in geoms]
  info = dict(robot_geoms=[m.geom(g).name or f'{m.body(int(gb[g])).name}/g{g}' for g in geoms], handles=[[m.body(b).name for b in h] for h in hb],
              scored=[m.body(b).name for b in sorted(scored)], tools=[m.body(b).name for b in sorted(touches_scored)])
  return mm, geoms, hb, info


def make_reach(task, w):
  mm, geoms, hb, info = reach_spec(task)
  INFO.update(info)
  nb = max(len(h) for h in hb) if hb else 0
  if not geoms or w == 0:
    return None
  gi = jp.asarray(geoms, int)
  hbi = jp.asarray([h + [h[0]] * (nb - len(h)) for h in hb], int)   # pad with the first handle
  nq = task.model.nq
  d0 = mjx.make_data(mm, impl='jax')

  mode = os.environ.get('REACH_MODE', 'sum')
  INFO['mode'] = mode
  # centroid mode: per handle b, the centroid of the robot geoms whose first handle is b (the pinch point / fingertip
  # centroid) is pulled to c_b; it reaches c_b only when the geoms are on opposite sides (enclosing), and opening or
  # closing the jaws does not move it (the per-geom 'sum' mode rewards closing them -> side-hug local minimum, R10 lift s0)
  first = [h[0] for h in hb]
  ub = sorted(set(first))
  Wc = np.zeros((len(ub), len(geoms)))
  for i, b in enumerate(first):
    Wc[ub.index(b), i] = 1.0
  Wc = jp.asarray(Wc / Wc.sum(1, keepdims=True)); ubi = jp.asarray(ub, int)

  def reach(x):
    d = mjx.kinematics(mm, d0.replace(qpos=jp.asarray(x[:nq])))
    pg = d.geom_xpos[gi]                       # (G, 3)
    if mode == 'centroid':
      return w * jp.sum((Wc @ pg - d.xipos[ubi]) ** 2)
    cb = d.xipos[hbi]                          # (G, nb, 3)
    d2 = jp.sum((pg[:, None, :] - cb) ** 2, -1)
    return w * jp.sum(jp.min(d2, 1))
  return reach


def apply(w=None):
  from mujodico.examples.methods import transcription_lifted_multiple_shooting as T
  w = float(os.environ.get('REACH_W', '0')) if w is None else float(w)
  assert os.environ.get('IPPAS_EXPORT', None) == '', "set IPPAS_EXPORT='' with the reach patch"
  cls = T.LiftedMultipleShootingTranscription
  if getattr(cls, '_reach_patched', False):
    return
  orig = cls.__init__

  def __init__(self, task, *a, **k):
    orig(self, task, *a, **k)
    reach = make_reach(task, w)
    if reach is not None:
      sc = self.stage_cost
      self.stage_cost = lambda x, ww, params: sc(x, ww, params) + reach(x)
      print('reach patch:', w, INFO, flush=True)
  cls.__init__ = __init__
  cls._reach_patched = True
