"""Contact-location offset patch (HANDOFF_contact_location_lifting.md section 6.1), process-local.

Wraps mjx._src.collision_driver.collision: while an offset context is active, the world positions (d.geom_xpos) of the
lifted geoms are shifted by `delta` before the colliders run, and restored afterwards.  Every collider type sees the
shifted geom, so gap, normal and point stay mutually consistent (one evaluation of the existing collider).  The contact
Jacobian is built from the (shifted) contact point and the geom's own body, so the force is two-sided (D2): it acts on
the object at the displaced point and reacts on the robot body that carries the geom.

`delta` is passed as a traced array through a Python-level context (set inside the traced step function, read at trace
time by the wrapped collider), so no model change (nuserdata) is needed and the context is exact under jit / scan / vmap
/ grad, as long as the context is entered INSIDE the function being traced (same trace).

Modes
  shift  (default) the real geom itself is shifted ("shifted-geom mode"; E1a check 1: delta = 0 is bit-identical)
  ghost  geoms are ghost duplicates compiled into the model (loc_tasks.py); the shift is applied to them only

Frames (D3)
  world  delta in world coordinates
  object delta in the frame of the object geom `obj_geom[k]` (rotated by its geom_xmat)

Usage
  import loc_patch; loc_patch.install()
  with loc_patch.offsets(geom_ids, delta):          # geom_ids: static np int array (K,), delta: (K, 3) traced
      d = mjx.forward(m, d)
"""
import contextlib
import numpy as np

_STATE = dict(geoms=None, delta=None, frame='world', obj_geoms=None)
_ORIG = None


def install():
  """Idempotent: wrap collision_driver.collision (forward.fwd_position looks it up on the module at trace time)."""
  global _ORIG
  from mujodico.mjx._src import collision_driver as cd
  if _ORIG is not None:
    return
  _ORIG = cd.collision

  def collision(m, d):
    st = _STATE
    if st['delta'] is None:
      return _ORIG(m, d)
    gid = st['geoms']; dl = st['delta']
    xpos = d.geom_xpos
    if st['frame'] == 'object':
      R = d.geom_xmat[st['obj_geoms']]                      # (K, 3, 3)
      dl = (R @ dl[..., None])[..., 0]
    d2 = d.replace(geom_xpos=xpos.at[gid].add(dl))
    d2 = _ORIG(m, d2)
    return d2.replace(geom_xpos=xpos)

  cd.collision = collision


def uninstall():
  global _ORIG
  from mujodico.mjx._src import collision_driver as cd
  if _ORIG is not None:
    cd.collision = _ORIG
    _ORIG = None


@contextlib.contextmanager
def offsets(geoms, delta, frame='world', obj_geoms=None):
  """Active offset context.  geoms: static int array (K,); delta: (K, 3) array (traced OK); None delta = no-op."""
  if _ORIG is None:
    install()
  old = dict(_STATE)
  _STATE.update(geoms=None if geoms is None else np.asarray(geoms, int), delta=delta, frame=frame,
                obj_geoms=None if obj_geoms is None else np.asarray(obj_geoms, int))
  try:
    yield
  finally:
    _STATE.clear(); _STATE.update(old)


def free_body_geom_mask(m):
  """bool per geom: the geom's body (or an ancestor) has a free joint (movable object)."""
  gb = np.asarray(m.geom_bodyid); par = np.asarray(m.body_parentid)
  ja = np.asarray(m.body_jntadr); jn = np.asarray(m.body_jntnum); jt = np.asarray(m.jnt_type)
  nb = par.shape[0]; free = np.zeros(nb, bool)
  for b in range(1, nb):
    c = b
    while c > 0:
      if any(int(jt[j]) == 0 for j in range(ja[c], ja[c] + jn[c])):
        free[b] = True; break
      c = int(par[c])
  return free[gb]


def lifted_pairs(mjmodel, scope='robot-object', candidates=None, tool_regex=None):
  """Static list of (robot_geom, object_geom) pairs that the model can collide (contype/conaffinity or <pair>), with
  scope robot-object: robot geom (round_patch.robot_geom_mask) vs a geom on a free body.  Returns (robot_geoms (K,),
  object_geoms (K,)) with one entry per robot geom (a robot geom with several object partners keeps the first; the
  shift is per geom in shift mode).  `candidates` restricts the robot geoms (e.g. fingertips)."""
  import round_patch
  m = mjmodel
  rob = round_patch.robot_geom_mask(m); fre = free_body_geom_mask(m)
  ct = np.asarray(m.geom_contype); ca = np.asarray(m.geom_conaffinity)
  pairs = []
  for g1 in range(m.ngeom):
    if not rob[g1] or (candidates is not None and g1 not in candidates):
      continue
    for g2 in range(m.ngeom):
      if fre[g2] and not rob[g2] and ((ct[g1] & ca[g2]) or (ct[g2] & ca[g1])):
        pairs.append((g1, g2))
  for i in range(m.npair):
    g1, g2 = int(m.pair_geom1[i]), int(m.pair_geom2[i])
    for a, b in ((g1, g2), (g2, g1)):
      if rob[a] and fre[b] and not rob[b]:
        pairs.append((a, b))
  if tool_regex:   # D6 tool-target scope: geoms of a free body (the tool) whose name matches, vs geoms of OTHER free bodies
    import re
    gb = np.asarray(m.geom_bodyid)
    for g1 in range(m.ngeom):
      if not (fre[g1] and re.search(tool_regex, m.geom(g1).name or '')):
        continue
      for g2 in range(m.ngeom):
        if fre[g2] and gb[g2] != gb[g1] and ((ct[g1] & ca[g2]) or (ct[g2] & ca[g1])):
          pairs.append((g1, g2))
  seen = {}
  for a, b in pairs:
    seen.setdefault(a, b)
  rg = np.array(sorted(seen), int)
  return rg, np.array([seen[g] for g in rg], int)
