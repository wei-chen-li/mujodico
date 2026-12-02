"""Planning-only object responsiveness (2026-11-25, after the far-field probe): make the object respond more strongly to
near contact in the PLANNING model only; the judge (truem, sim_true) keeps the true task.
  PLAN_INERTIA = s      every free body's rotational inertia x s in planning models (mass unchanged)
  PLAN_MODEL   = Task   planning models are built from this registered task's model (same joints / bodies / actuators,
                        e.g. GripperCubeNarrowLift: the cube on 4 narrow feet, box face off the table), judge from the task
Planning vs judge: the static far-field marker (planning models are built with far_field_margin >= 0), as round_patch /
visc_patch.  Wraps trajopt.lifted_shooting_transcription; apply AFTER fulllaw_patch.  Requires IPPAS_EXPORT=''."""
import os, copy
import numpy as np
import mujoco

_CACHE = {}


def _env():
  return dict(inertia=float(os.environ.get('PLAN_INERTIA', '1') or 1), model=os.environ.get('PLAN_MODEL', '') or None)


def _check_same(a, b):
  assert (a.nq, a.nv, a.nu, a.nbody, a.njnt) == (b.nq, b.nv, b.nu, b.nbody, b.njnt), 'planning model has different dims'
  for i in range(a.nbody):
    assert a.body(i).name == b.body(i).name, f'body {i}: {a.body(i).name} vs {b.body(i).name}'
  for i in range(a.nu):
    assert np.allclose(a.actuator_biasprm[i, :3], b.actuator_biasprm[i, :3]) and np.allclose(a.actuator_ctrlrange[i], b.actuator_ctrlrange[i]), f'actuator {i} differs'


def planning_model(mjmodel, cfg):
  key = (id(mjmodel), cfg['inertia'], cfg['model'])
  if key in _CACHE:
    return _CACHE[key]
  m = mjmodel
  if cfg['model']:
    import bench_tasks as T
    pm = T.TASKS[cfg['model']](0).model
    _check_same(mjmodel, pm)
    m = pm
  if cfg['inertia'] != 1.0:
    m = copy.deepcopy(m)
    for j in range(m.njnt):
      if m.jnt_type[j] == mujoco.mjtJoint.mjJNT_FREE:
        m.body_inertia[int(m.jnt_bodyid[j])] *= cfg['inertia']
  _CACHE[key] = m
  return m


def apply():
  from mujodico import trajopt
  from mujodico.trajopt._src import transcriptions as _tr
  cur = trajopt.lifted_shooting_transcription
  if getattr(cur, '_support_cfg', None) is not None:
    return
  assert os.environ.get('IPPAS_EXPORT', None) == '', 'support_patch needs IPPAS_EXPORT=""'
  cfg = _env()

  def lifted_shooting_transcription(mjmodel, *a, **k):
    ffm = k.get('far_field_margin', None)
    # 2026-11-27 PLAN_STAGE=k: only the planning model whose far-field margin carries the +k e-9 marker (2 = the BLUR_SCHED
    # early-exploration model); unset: every planning model, as before
    st = os.environ.get('PLAN_STAGE')
    mk = None if ffm is None or ffm < 0 else round((ffm - round(ffm, 6)) * 1e9)
    _rms = os.environ.get('RAMP_MODEL', '').split(',') if os.environ.get('RAMP_MODEL') else []
    if mk is not None and 3 <= mk < 3 + len(_rms):   # mass ramp middle stages (marker +3e-9, +4e-9, ...; 2026-11-28 list)
      mjmodel = planning_model(mjmodel, dict(inertia=float(os.environ.get('RAMP_INERTIA', '1') or 1), model=_rms[mk - 3]))
      print('support patch: middle-stage model', _rms[mk - 3], flush=True)
    elif ffm is not None and ffm >= 0 and (not st or mk == int(st)):
      mjmodel = planning_model(mjmodel, cfg)
    elif ffm is not None and ffm >= 0 and st and os.environ.get('PLAN_MODEL_REST'):
      # 2026-11-29 pace (opt-in): with PLAN_STAGE set, every OTHER planning model (later explorations, LFDDP, cycles) is built
      # from PLAN_MODEL_REST instead of the true task (e.g. a lower pad friction = grip margin); the judge keeps the true task
      mjmodel = planning_model(mjmodel, dict(inertia=1.0, model=os.environ['PLAN_MODEL_REST']))
    return cur(mjmodel, *a, **k)

  lifted_shooting_transcription._support_cfg = cfg
  trajopt.lifted_shooting_transcription = lifted_shooting_transcription
  _tr.lifted_shooting_transcription = lifted_shooting_transcription
  print('support patch:', {'PLAN_INERTIA': cfg['inertia'], 'PLAN_MODEL': cfg['model']}, flush=True)
