"""Environment-recessive exploration model (2026-11-26, section 15): in the PLANNING model of the lifted IP only, the table's
sliding friction is ICE_MU (geom priority 1, so every table contact uses it instead of max(table, object)).

Why: the exploration is a barrier-driven drift (section 15.2); a one-sided pad force is balanced by table friction (up to ~0.6 N
on the 100 g cube) without moving the object, so the cost does not see it.  With a slippery support in the exploration model
any net horizontal pad force moves the object (cost), and only robot-internal force balance (an enclosing grasp) can hold large
pad forces; a push to a goal xy cannot be stopped there without enclosing the object either.
Planning vs judge: the static far-field marker (planning models have far_field_margin >= 0), as round_patch / visc_patch.  With
ROUND_SPLIT=1 the LFDDP / LPEC model (marker + 1e-9) keeps the true friction.  The true-law judge is never touched.
Requires IPPAS_EXPORT=''.  Apply AFTER fulllaw_patch / support_patch (wraps whatever transcription is installed)."""
import os, copy
import numpy as np

_CACHE = {}


def icy(mjmodel, mu):
  key = (id(mjmodel), mu)
  if key not in _CACHE:
    m = copy.deepcopy(mjmodel)
    # 2026-11-30 (pace) ICE_GEOMS=name,name: the environment geoms made slippery (default: the table only).  Block / stack tasks:
    # ICE_GEOMS=table,cubeB -> the support block's face no longer jams a gripped cube in the exploration model
    for nm in os.environ.get('ICE_GEOMS', 'table').split(','):
      g = m.geom(nm.strip()).id
      m.geom_friction[g, 0] = mu
      m.geom_priority[g] = 1
    _CACHE[key] = m
  return _CACHE[key]


def apply():
  mu = float(os.environ.get('ICE_MU', '0') or 0)
  if mu <= 0:
    return
  from mujodico import trajopt
  from mujodico.trajopt._src import transcriptions as _tr
  cur = trajopt.lifted_shooting_transcription
  if getattr(cur, '_ice_mu', None) is not None:
    return
  assert os.environ.get('IPPAS_EXPORT', None) == '', 'ice_patch needs IPPAS_EXPORT=""'
  split = os.environ.get('ROUND_SPLIT') == '1' or os.environ.get('ICE_SPLIT') == '1'

  def lifted_shooting_transcription(mjmodel, *a, **k):
    ffm = k.get('far_field_margin', None)
    if ffm is not None and ffm >= 0:
      frac = abs(float(ffm) * 1e9 - round(float(ffm) * 1e9 / 1e7) * 1e7)   # 1 = the +1e-9 LFDDP marker, 2 = +2e-9 (BLUR_SCHED early model)
      ist = os.environ.get('ICE_STAGE')   # 2026-11-27 (nx): ICE_STAGE=2 -> only the stage-1 exploration model (+2e-9 marker)
      if ist and abs(frac - float(ist)) >= 0.25:
        print('ice_patch: model keeps the true table friction (ICE_STAGE=%s, far-field margin %.10f)' % (ist, ffm), flush=True)
      elif not (split and abs(frac - 1.0) < 0.25):
        mjmodel = icy(mjmodel, mu)
        print('ice_patch: planning model with table friction', mu, '(far-field margin %.10f)' % ffm, flush=True)
      else:
        print('ice_patch: LFDDP model keeps the true table friction (far-field margin %.10f)' % ffm, flush=True)
    return cur(mjmodel, *a, **k)

  lifted_shooting_transcription._ice_mu = mu
  trajopt.lifted_shooting_transcription = lifted_shooting_transcription
  _tr.lifted_shooting_transcription = lifted_shooting_transcription
  print('ice patch:', {'ICE_MU': mu, 'split': split, 'geoms': os.environ.get('ICE_GEOMS', 'table')}, flush=True)
