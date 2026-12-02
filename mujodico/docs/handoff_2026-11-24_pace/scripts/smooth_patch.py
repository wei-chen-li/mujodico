"""Process-local patch: smoothness costs for a REFINEMENT phase (2026-11-24).
stage_cost += SMOOTH_JV * sum_{actuated joints} qvel^2  +  SMOOTH_OV * sum_{free objects} relu(|v_lin| - SMOOTH_VMAX)^2
Robot joint speeds (wrist bobbing, jaw open/close cycles) and a hinge on object speed (no charge below SMOOTH_VMAX, so a
slow lift costs nothing -- unlike the old stage cost on cube velocity, which stopped the solver lifting at all).
Generic: actuated joints from the actuators, objects = free bodies.  Requires IPPAS_EXPORT=''."""
import os
import numpy as np
import sys
import jax
import jax.numpy as jp
import mujoco


def sys_path_round():
  sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))


def apply():
  from mujodico.examples.methods import transcription_lifted_multiple_shooting as T
  assert os.environ.get('IPPAS_EXPORT', None) == ''
  wj0 = float(os.environ.get('SMOOTH_JV', '0')); wo = float(os.environ.get('SMOOTH_OV', '0'))
  kappa = float(os.environ.get('SMOOTH_KAPPA', '0') or 0)   # 2026-11-25: scale-free form, wj = kappa * max diag(task.Q)
  vmax = float(os.environ.get('SMOOTH_VMAX', '0.3'))
  aw = float(os.environ.get('SMOOTH_AW', '0') or 0)   # 2026-11-30: hinge on free-body ANGULAR speed above SMOOTH_WMAX (rad/s)
  wmax = float(os.environ.get('SMOOTH_WMAX', '2.0'))
  cls = T.LiftedMultipleShootingTranscription
  if getattr(cls, '_smooth_patched', False):
    return
  orig = cls.__init__

  def __init__(self, task, *a, **k):
    orig(self, task, *a, **k)
    m = task.model
    wj = wj0
    if kappa > 0:
      Qd = np.asarray(task.Q); Qd = np.diag(Qd) if Qd.ndim == 2 else Qd
      wj = kappa * float(np.max(Qd))
    jv = sorted({m.nq + int(m.jnt_dofadr[int(m.actuator_trnid[i, 0])]) for i in range(m.nu)
                 if m.actuator_trntype[i] == mujoco.mjtTrn.mjTRN_JOINT})
    ov = [m.nq + int(m.jnt_dofadr[j]) for j in range(m.njnt) if m.jnt_type[j] == mujoco.mjtJoint.mjJNT_FREE]
    jvi = jp.asarray(jv, int); ovi = jp.asarray(ov, int)
    form = os.environ.get('SMOOTH_FORM', 'joint')   # 2026-11-25 HANDOFF_model_homotopy.md 6.2: joint | ke | geom
    jw = jp.ones(len(jv))
    if form == 'ke':     # diagonal of the mass matrix at the start pose, normalized by its max over the actuated dofs
      d0 = mujoco.MjData(m); d0.qpos[:] = np.asarray(task.x_0)[:m.nq]; mujoco.mj_forward(m, d0)
      Mf = np.zeros((m.nv, m.nv)); mujoco.mj_fullM(m, d0, Mf)
      md = np.array([Mf[i - m.nq, i - m.nq] for i in jv]); jw = jp.asarray(md / md.max())
    gterm = None
    if form == 'geom':   # Cartesian speed of the robot's contact geoms (robot geoms in a collision pair with a non-robot geom)
      from mujodico import mjx
      sys_path_round()
      import round_patch as _RP
      rob = _RP.robot_geom_mask(m)
      def _pairs_with_nonrobot(g):
        for h in range(m.ngeom):
          if rob[h] or m.geom_bodyid[h] == m.geom_bodyid[g]:
            continue
          if (m.geom_contype[g] & m.geom_conaffinity[h]) or (m.geom_contype[h] & m.geom_conaffinity[g]):
            return True
        return False
      cg = [g for g in range(m.ngeom) if rob[g] and _pairs_with_nonrobot(g)]
      # robot joints (hinge/slide): qpos tangent = qvel
      rbody = _RP.robot_body_mask(m)
      rj = [j for j in range(m.njnt) if m.jnt_type[j] in (mujoco.mjtJoint.mjJNT_HINGE, mujoco.mjtJoint.mjJNT_SLIDE) and rbody[m.jnt_bodyid[j]]]
      qa = jp.asarray([int(m.jnt_qposadr[j]) for j in rj], int); da = jp.asarray([m.nq + int(m.jnt_dofadr[j]) for j in rj], int)
      mm = mjx.put_model(m, impl='jax'); dd = mjx.make_data(mm, impl=mm.impl); cgi = jp.asarray(cg, int)
      def xpos(q):
        return mjx.kinematics(mm, dd.replace(qpos=q)).geom_xpos[cgi]
      def gterm(x):
        dq = jp.zeros(m.nq).at[qa].set(x[da])
        _, v = jax.jvp(xpos, (x[:m.nq],), (dq,))
        return jp.sum(v * v) / len(cg)
      print('smooth patch geom form: contact geoms', [m.geom(g).name for g in cg], flush=True)
    def term(x):
      c = wj * (gterm(x) if gterm is not None else jp.sum(jw * x[jvi] ** 2))
      if len(ov):
        v = jp.stack([x[ovi + i] for i in range(3)], 1)
        sp = jp.sqrt(jp.sum(v * v, 1) + 1e-12)
        c = c + wo * jp.sum(jp.maximum(sp - vmax, 0.0) ** 2)
        if aw > 0:
          w_ = jp.stack([x[ovi + 3 + i] for i in range(3)], 1)
          c = c + aw * jp.sum(jp.maximum(jp.sqrt(jp.sum(w_ * w_, 1) + 1e-12) - wmax, 0.0) ** 2)
      return c
    sc = self.stage_cost
    self.stage_cost = lambda x, ww, params: sc(x, ww, params) + term(x)
    print('smooth patch:', dict(SMOOTH_FORM=form, SMOOTH_KAPPA=kappa, SMOOTH_JV=wj, SMOOTH_OV=wo, SMOOTH_VMAX=vmax, n_joint_vel=len(jv), n_objects=len(ov)), flush=True)
  cls.__init__ = __init__
  cls._smooth_patched = True
