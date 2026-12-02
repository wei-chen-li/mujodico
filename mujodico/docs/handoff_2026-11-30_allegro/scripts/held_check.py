"""Held-tool / placed-object checks that cannot be gamed (2026-11-30, user: "fix the held-tool end condition so it can't be gamed").

"Held" = over the end window, NOTHING but the robot exerts force on the tool: every true-law contact force between the tool body and a
non-robot body (table, fixtures, targets, other objects) is ~0.  A tool tipped over, propped on a fixture, leaning on the table or lying on
a target fails, whatever its origin height; a tool resting in / on the hand passes.

PLACED (2026-11-30 23:30, the mirror): support_mask(task, obj, robot=True) masks the contacts between obj and the ROBOT; an object is
placed only if the robot exerts ~0 force on it over the end window (with the goal pose + at rest, it must be resting on its support).

support_mask(task, tool) -> bool mask over the true law's contact-force vector (the `cf` returned by true_step / IppasLiftedMultipleShooting
rollouts): True on the components of contacts between `tool` and any non-robot body.  The order is MJX's fixed candidate-contact order
(trajopt/_src/transcriptions._extract_contact_indices), rebuilt here from the same model.
"""
import numpy as np


def robot_bodies(m):
  act = {int(m.jnt_bodyid[int(m.actuator_trnid[a, 0])]) for a in range(m.nu)}
  rob = set()
  for b in range(m.nbody):
    c = b
    while c > 0:
      if c in act:
        rob.add(b); break
      c = int(m.body_parentid[c])
  return rob


def support_mask(task, tool, n_total=None, robot=False):
  import jax
  from mujodico import mjx
  m = task.model
  model = mjx.put_model(m, impl='jax', contact_approximation=task.contact_approx, contact_smoothing=task.contact_smoothing)
  data = jax.jit(mjx.fwd_position)(model, mjx.make_data(model, impl=model.impl))
  efc_type = np.asarray(data._impl.efc_type)
  cf_addr = np.nonzero((efc_type == mjx.ConstraintType.CONTACT_FRICTIONLESS) | (efc_type == mjx.ConstraintType.CONTACT_PYRAMIDAL) |
                       (efc_type == mjx.ConstraintType.CONTACT_ELLIPTIC))[0]
  pos = {int(e): i for i, e in enumerate(cf_addr)}
  geom = np.asarray(data._impl.contact.geom); dim = np.asarray(data._impl.contact.dim); ea = np.asarray(data._impl.contact.efc_address)
  tb = int(m.jnt_bodyid[m.joint(tool).id]); rob = robot_bodies(m)
  mask = np.zeros(len(cf_addr) if n_total is None else n_total, bool); pairs = []
  for i in range(len(ea)):
    b1, b2 = int(m.geom_bodyid[geom[i, 0]]), int(m.geom_bodyid[geom[i, 1]])
    if tb not in (b1, b2):
      continue
    other = b2 if b1 == tb else b1
    if other == tb or ((other in rob) != robot):   # robot=False: non-robot supports (HELD);  robot=True: robot contacts (PLACED)
      continue
    e0 = int(ea[i])
    if e0 not in pos:
      continue
    for k in range(int(dim[i]) if efc_type[e0] == mjx.ConstraintType.CONTACT_ELLIPTIC else 1):
      if e0 + k in pos:
        mask[pos[e0 + k]] = True
    pairs.append((m.geom(int(geom[i, 0])).name, m.geom(int(geom[i, 1])).name))
  return mask, pairs


def support_force(cfs, mask, window):
  """max over the last `window` steps of the total |force| on the tool from non-robot bodies (numpy)."""
  c = np.abs(np.asarray(cfs)[-window:][:, :mask.size][:, mask])
  return float(c.sum(1).max()) if c.size else 0.0
