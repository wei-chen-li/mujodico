"""Process-local patch: closure term (closure.py) in the planning stage cost of PLF-V (HANDOFF_closure.md 4.4).

Wraps LiftedMultipleShootingTranscription.__init__ so that stage_cost(x, w, params) += CLOSURE_W * params.aux_w * l_clos(x)
(aux_w = 1 unless the solver's homotopy sets it per smoothing level, HOMO_* in lfddp_v_bench.py) with a FIXED
length scale CLOSURE_ELL (default 0.05 m) and blur CLOSURE_G (default 0).  Both PLF-V stages (lifted IP and LFDDP, whose
Hessian is jax.hessian of the stage cost: exact, indefinite) read trans.stage_cost.  The terminal cost and the true-law
judge are untouched.  Other options via closure.from_env: CLOSURE_TIER, CLOSURE_DIRS, CLOSURE_NDIR, CLOSURE_OBJ.
Requires IPPAS_EXPORT='' (the export cache does not see this patch).
"""
import os
import jax.numpy as jp

INFO = {}


def apply(w=None):
  from mujodico.examples.methods import transcription_lifted_multiple_shooting as T
  import closure as CL
  w = float(os.environ.get('CLOSURE_W', '0')) if w is None else float(w)
  ell = float(os.environ.get('CLOSURE_ELL', '0.05')); g = float(os.environ.get('CLOSURE_G', '0'))
  assert os.environ.get('IPPAS_EXPORT', None) == '', "set IPPAS_EXPORT='' with the closure patch"
  cls = T.LiftedMultipleShootingTranscription
  if getattr(cls, '_closure_patched', False):
    return
  orig = cls.__init__

  def __init__(self, task, *a, **k):
    orig(self, task, *a, **k)
    if w <= 0:
      return
    try:
      C = CL.from_env(task)
    except ValueError as e:   # no free body paired with a robot geom (e.g. planar slide/hinge objects): term off
      print('closure patch: no free-body objects in the contact list, term OFF for', type(task).__name__, repr(e)[:80], flush=True)
      return
    if C.nO == 0:
      return
    sc = self.stage_cost
    act = os.environ.get('CLOSURE_ACT', 'dist')
    if act in ('force', 'hybrid'):   # F2: activation from the contact law's normal impulses, evaluated in the cost
      from mujodico.trajopt._src import transcriptions as trx
      mmc = trx.mjx.put_model(task.model, impl='jax', contact_approximation=task.contact_approx, contact_smoothing=task.contact_smoothing)
      _, cts = trx._extract_contact_indices(mmc)
      Gf = C.force_rows(cts)
      nu = task.nu; ncf = self.nw - nu
      beta = float(os.environ.get('CLOSURE_BETA', '1' if act == 'force' else '0.5'))
      nrm = float(os.environ.get('CLOSURE_NREF', '1'))
      epsF = self.contact_smoothing * float(os.environ.get('CLOSURE_FSIG', '1'))
      trans = self
      def term(x, ww, aw):
        cf = -trans.stage_equality(x, jp.concatenate([ww[:nu], jp.zeros(ncf)]), None, epsF)
        return C.cost(x, w * aw, ell, g, N=Gf @ cf, beta=beta, nref_mult=nrm)
      self.stage_cost = lambda x, ww, params: sc(x, ww, params) + term(x, ww, getattr(params, 'aux_w', 1.0))
      INFO.update(act=act, beta=beta, nref_mult=nrm, eps_force=epsF)
    else:
      self.stage_cost = lambda x, ww, params: sc(x, ww, params) + C.cost(x, w * getattr(params, 'aux_w', 1.0), ell, g)
    INFO.update(w=w, ell=ell, g=g, softmin=C.softmin, tier=C.tier, dirs=C.mode, obj=C.objw, objects=[o['name'] for o in C.O],
                geoms=[[task.model.geom(i).name for i in o['geoms']] for o in C.O])
    print('closure patch:', INFO, flush=True)
  cls.__init__ = __init__
  cls._closure_patched = True
