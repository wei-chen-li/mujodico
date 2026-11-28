"""Force-capped exploration (2026-11-28 fixes, refinement of fix 2): in the planning model(s) whose far-field margin carries
the marker FCAP_STAGE (2 = the BLUR_SCHED early stage of the first exploration; unset = every planning model), the lifted
contact forces of ROBOT-OBJECT contacts get the upper bound FCAP newtons on their normal force (pyramidal basis components
<= FCAP / (2 (dim - 1)), elliptic normal <= FCAP).  The consistency equality cf = Phi(x, u) then forbids pressing harder
than FCAP: with an immovable planning object the exploration can shape the approach but cannot press.  Environment
contacts (object-table, object-object) and the far-field candidates are untouched.  Requires IPPAS_EXPORT=''."""
import os
import numpy as np
import mujoco


def _robot_bodies(m):
  act = {int(m.actuator_trnid[a, 0]) for a in range(m.nu) if m.actuator_trntype[a] == mujoco.mjtTrn.mjTRN_JOINT}
  rob = np.zeros(m.nbody, bool)
  for b in range(1, m.nbody):
    rob[b] = any(int(m.body_jntadr[b]) + i in act for i in range(int(m.body_jntnum[b]))) or rob[int(m.body_parentid[b])]
  return rob


def apply():
  from mujodico import trajopt, mjx
  from mujodico.trajopt._src import transcriptions as trx
  cur = trajopt.lifted_shooting_transcription
  if getattr(cur, '_fcap', None) is not None:
    return
  assert os.environ.get('IPPAS_EXPORT', None) == '', 'fcap_patch needs IPPAS_EXPORT=""'
  F = float(os.environ['FCAP']); st = os.environ.get('FCAP_STAGE')

  def lifted_shooting_transcription(mjmodel, *a, **k):
    out = cur(mjmodel, *a, **k)
    ffm = k.get('far_field_margin', None)
    mk = None if ffm is None or ffm < 0 else round((ffm - round(ffm, 6)) * 1e9)
    if ffm is None or ffm < 0 or (st is not None and mk != int(st)):
      return out
    dyn, eq, ineq, (lb, ub) = out
    m = mjmodel
    mm = mjx.put_model(m, impl='jax', contact_approximation=k.get('contact_approximation', a[0] if a else None),
                       contact_smoothing=k.get('contact_smoothing', a[1] if len(a) > 1 else None))
    cf_addr, contacts = trx._extract_contact_indices(mm)
    d0 = mjx.make_data(mm, impl=mm.impl); d0 = mjx.fwd_position(mm, d0)
    geom = np.asarray(d0._impl.contact.geom)
    rob = _robot_bodies(m)
    free = np.zeros(m.nbody, bool)
    for j in range(m.njnt):
      if m.jnt_type[j] == mujoco.mjtJoint.mjJNT_FREE:
        free[int(m.jnt_bodyid[j])] = True
    ub = np.array(ub, float, copy=True); n_cap = 0
    for i, ct in enumerate(contacts):
      b1, b2 = int(m.geom_bodyid[int(geom[i][0])]), int(m.geom_bodyid[int(geom[i][1])])
      if not ((rob[b1] and free[b2] and not rob[b2]) or (rob[b2] and free[b1] and not rob[b1])):
        continue
      if ct.type == trx._Contact.Type.PYRAMIDAL:
        nb = 2 * (ct.dim - 1); ub[m.nu + ct.cf_index:m.nu + ct.cf_index + nb] = F / nb
      else:
        ub[m.nu + ct.cf_index] = F
      n_cap += 1
    print(f'fcap_patch: {n_cap} robot-object contacts capped at {F} N (planning model marker {mk})', flush=True)
    return dyn, eq, ineq, (lb, ub)

  lifted_shooting_transcription._fcap = F
  trajopt.lifted_shooting_transcription = lifted_shooting_transcription
