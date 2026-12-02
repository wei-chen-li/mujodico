"""TGATE as a LOCAL patch (E0-b only; no package edit): friction of a pyramidal contact scaled by s(dist),
s = 1 when touching (dist <= 0), 0 beyond MARGIN (linear in between).  With s = 0 the four edges of a contact are
four copies of the normal row (J = n), so no tangential force can act across a gap.

usage:  import tgate_patch; tgate_patch.enable(margin=5e-4)   (before any jit trace; clear cached simulators)
        tgate_patch.disable()
"""
import os
import jax
import jax.numpy as jp
from mujodico.mjx._src import constraint as C
from mujodico.mjx._src import support

_ORIG = C._efc_contact_pyramidal
MARGIN = 5e-4
SCOPE = 'all'   # 'all': every law; 'true': only where contact_smoothing == 0 (the judge / true law), planning laws ungated


def _gate(pos):
  return jp.clip(1.0 - pos / MARGIN, 0.0, 1.0)


def _efc_contact_pyramidal_tgate(m, d, condim):
  import numpy as np
  con_id = np.nonzero(d._impl.contact.dim == condim)[0]
  if con_id.size == 0:
    return None

  @jax.vmap
  def rows(c):
    pos = c.dist - c.includemargin
    active = (pos < 0) | C._persistent_active(m)
    body1, body2 = jp.array(m.geom_bodyid)[c.geom]
    jac1p, jac1r = support.jac(m, d, c.pos, body1)
    jac2p, jac2r = support.jac(m, d, c.pos, body2)
    diff = c.frame @ (jac2p - jac1p).T
    if condim > 3:
      diff = jp.concatenate((diff, (c.frame @ (jac2r - jac1r).T)), axis=0)
    fri0 = jp.repeat(c.friction[: condim - 1], 2, axis=0).at[1::2].mul(-1)
    g = _gate(pos)
    if SCOPE == 'true':                           # gate only the unsmoothed (true) law; smoothing is a runtime value
      g = jp.where(jp.asarray(m.opt._impl.contact_smoothing) > 0, 1.0, g)
    fri = fri0 * g                                # <-- TGATE: no friction direction across a gap
    j = diff[0] + jp.repeat(diff[1:condim], 2, axis=0) * fri[:, None]
    invweight = m.body_invweight0[body1, 0] + m.body_invweight0[body2, 0]   # unchanged (uses ungated mu)
    invweight = invweight + fri0[0] * fri0[0] * invweight
    invweight = invweight * 2 * fri0[0] * fri0[0] / m.opt.impratio
    return C._row(j * active, pos * active, pos, invweight, c.solref, c.solimp, c.includemargin, jp.zeros_like(pos))

  contact = jax.tree_util.tree_map(lambda x: x[con_id], d._impl.contact)
  return jax.tree_util.tree_map(jp.concatenate, rows(contact))


def enable(margin=5e-4, scope=None):
  global MARGIN, SCOPE
  MARGIN = float(margin)
  SCOPE = scope or os.environ.get('TGATE_SCOPE', 'all')
  C._efc_contact_pyramidal = _efc_contact_pyramidal_tgate


def disable():
  C._efc_contact_pyramidal = _ORIG
