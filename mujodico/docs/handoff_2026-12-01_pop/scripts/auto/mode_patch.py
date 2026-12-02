"""MODE: a mode-fixed contact schedule inside the backbone's lifted-IP explorations (HANDOFF_auto_geometry.md, 2026-12-02).

The schedule comes from the automated pipeline's sampler: robot slot geoms, the object's geoms, knot times tk (N+1) and a
contact flag per (knot interval, slot). It is imposed on the lifted contact forces of the IP EXPLORATION transcriptions only
(far-field margin marker not None and not +1, as fric_patch); the true law (judge) and LFDDP never see it.

Appended stage inequalities (evaluated at the stage state x; time t = x[clock], so the task must be a held 'H' variant with
the clock joint):
  scheduled slot g at time t:      sum over the rows of pairs (g, object geom) of the normal force  - FMIN * on_g(t) >= 0
  every robot-object contact row:  EPS + BIG * (1 - off_r(t)) - normal force of the row >= 0
where on_g(t) = 1 when g is scheduled at t, off_r(t) = 1 when the row's robot geom is NOT scheduled at t. Both are trivially
satisfied where they do not apply (forces are >= 0 by the existing bounds). Normal force of a contact: sum of its pyramidal
edges, or the first entry of an elliptic / frictionless contact.
env: MODE_SCHED=<npz> (enables), MODE_FMIN (N, default 0.1), MODE_EPS (N, default 0.02).
Enable BEFORE any IppasLiftedMultipleShooting is built.
"""
import os, sys
import numpy as np
import jax
import jax.numpy as jp
import mujoco
from mujodico import mjx
from mujodico import trajopt
from mujodico.trajopt._src import transcriptions as _trx

_PREV = None
SCHED = None
FMIN, EPS, BIG, GAP = 0.1, 0.02, 1e3, 0.001
DIAG = False
_LAST = {}


def _record(t, f, g, flag):
    t = np.asarray(t); f = np.asarray(f); g = np.asarray(g); flag = np.asarray(flag)
    for i in range(t.size if t.ndim else 1):
        ti = float(t.ravel()[i]) if t.ndim else float(t)
        _LAST[round(ti, 3)] = (np.atleast_2d(f)[i if f.ndim > 1 else 0], np.atleast_2d(g)[i if g.ndim > 1 else 0], np.atleast_2d(flag)[i if flag.ndim > 1 else 0])


def _report():
    if not _LAST: return
    print('MODE_DIAG: last evaluated value per stage time: t | scheduled | slot normal force (N) | slot min gap (mm)', flush=True)
    for t in sorted(_LAST):
        f, g, fl = _LAST[t]
        print(f'MODE_DIAG t {t:5.2f} | on {[int(v) for v in fl]} | fn {np.round(f, 3).tolist()} | gap mm {np.round(1e3 * g, 2).tolist()}', flush=True)

INFO = []


def _marker(ffm):
    if ffm is None: return None
    return int(round((float(ffm) - round(float(ffm), 4)) * 1e9))


def _in_scope(ffm):
    m = _marker(ffm); return m is not None and m != 1


def _contacts(model):
    data = jax.jit(mjx.fwd_position)(model, mjx.make_data(model, impl=model.impl))
    efc_type = np.asarray(data._impl.efc_type); ea = np.asarray(data._impl.contact.efc_address)
    dim = np.asarray(data._impl.contact.dim); geom = np.asarray(data._impl.contact.geom)
    kinds = (mjx.ConstraintType.CONTACT_FRICTIONLESS, mjx.ConstraintType.CONTACT_PYRAMIDAL, mjx.ConstraintType.CONTACT_ELLIPTIC)
    cfa = np.nonzero(np.isin(efc_type, [int(k) for k in kinds]))[0]; out = []
    for i, e in enumerate(ea):
        t = int(efc_type[e])
        if t not in [int(k) for k in kinds]: continue
        w = 2 * (int(dim[i]) - 1) if t == int(mjx.ConstraintType.CONTACT_PYRAMIDAL) else (int(dim[i]) if t == int(mjx.ConstraintType.CONTACT_ELLIPTIC) else 1)
        out.append(dict(type=t, cf=int(np.searchsorted(cfa, e)), width=w, geom=(int(geom[i, 0]), int(geom[i, 1]))))
    _contacts.cfa = cfa
    return out


def _wrapped(mjmodel, contact_approximation, contact_smoothing, u_bounds=None, sap_warmstart=False, far_field_margin=None, lookahead_ref=None):
    out = _PREV(mjmodel, contact_approximation, contact_smoothing, u_bounds=u_bounds, sap_warmstart=sap_warmstart,
                far_field_margin=far_field_margin, lookahead_ref=lookahead_ref)
    if SCHED is None or not _in_scope(far_field_margin): return out
    dynamics0, eq0, ineq0, wb0 = out
    nu = mjmodel.nu; ncf = int(np.asarray(wb0[0]).size) - nu
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', '..', 'handoff_2026-11-27_diag', 'scripts'))
    import diag_tasks
    ci = diag_tasks.clock_index(mjmodel)
    if ci is None: raise RuntimeError('MODE needs a held (clock) task variant')
    cq = int(ci[0])
    model = mjx.put_model(mjmodel, impl='jax', contact_approximation=contact_approximation, contact_smoothing=contact_smoothing)
    recs = _contacts(model)
    slots = [int(g) for g in SCHED['slots']]; obj = {int(g) for g in SCHED['obj_geoms']}
    tk = np.asarray(SCHED['tk'], float); on = np.asarray(SCHED['on'], float)          # (N,) knot-interval starts, (N, S) flags
    # rows: robot-object contacts; each with its robot geom's slot index (or -1 if the robot geom is not a slot)
    ro = [c for c in recs if (c['geom'][0] in obj) != (c['geom'][1] in obj) and
          any(g not in obj and int(mjmodel.body_weldid[mjmodel.geom_bodyid[g]]) != 0 for g in c['geom'])]
    if not ro: return out
    def normal_idx(c): return list(range(c['cf'], c['cf'] + c['width'])) if c['type'] == int(mjx.ConstraintType.CONTACT_PYRAMIDAL) else [c['cf']]
    rg = [next(g for g in c['geom'] if g not in obj) for c in ro]
    slot_of = np.array([slots.index(g) if g in slots else -1 for g in rg])
    # G (nrow, ncf): normal force of each robot-object row; A (S, nrow): rows of each slot
    G = np.zeros((len(ro), ncf)); A = np.zeros((len(slots), len(ro)))
    for r, c in enumerate(ro):
        for j in normal_idx(c): G[r, j] = 1.0
        if slot_of[r] >= 0: A[slot_of[r], r] = 1.0
    Gj, Aj = jp.asarray(G), jp.asarray(A); tkj = jp.asarray(tk); onj = jp.asarray(on); soj = jp.asarray(slot_of)
    fmin, eps, gtol = float(FMIN), float(EPS), float(GAP); S_ = len(slots)
    # gaps: signed distance of each robot-object contact row (efc_pos at its first force row), as lpec_step.gapf
    cfa = jp.asarray(_contacts.cfa); first = jp.asarray(np.array([c['cf'] for c in ro])); nq = mjmodel.nq
    d0 = mjx.make_data(model, impl=model.impl)
    Amask = jp.asarray(np.where(A > 0, 0.0, np.inf))                                                       # (S, nrow): rows of each slot
    def stage_inequality(x, w):
        cf = w[nu:nu + ncf]; t = x[cq]
        k = jp.clip(jp.searchsorted(tkj, t + 1e-9, side='right') - 1, 0, onj.shape[0] - 1); flag = onj[k]   # (S,)
        fn = Gj @ cf                                                                                       # (nrow,)
        need = Aj @ fn - fmin * flag                                                                       # (S,)
        row_on = jp.where(soj >= 0, flag[jp.clip(soj, 0, S_ - 1)], 0.0)
        cap = eps + BIG * row_on - fn                                                                      # (nrow,)
        gap = mjx.fwd_position(model, d0.replace(qpos=x[:nq]))._impl.efc_pos[cfa][first]                  # (nrow,)
        sgap = jp.min(gap[None, :] + Amask, axis=1)                                                        # (S,) min gap per slot
        close = gtol + BIG * (1 - flag) - jp.where(jp.isfinite(sgap), sgap, 0.0)                           # scheduled -> gap <= tol
        if DIAG: jax.debug.callback(_record, t, Aj @ fn, sgap, flag)
        return jp.concatenate([ineq0(x, w), need, cap, close])
    INFO.append(dict(ffm=far_field_margin, nrow=len(ro), slots=slots))
    print(f'MODE: schedule on {len(slots)} slots / {len(ro)} robot-object contact rows (fmin {fmin}, eps {eps}, gap {gtol}), far-field margin {far_field_margin}', flush=True)
    return dynamics0, eq0, stage_inequality, wb0


def enable(path=None):
    global _PREV, SCHED, FMIN, EPS
    path = path or os.environ.get('MODE_SCHED')
    if not path: return
    z = np.load(path); SCHED = {k: z[k] for k in z.files}
    global GAP, DIAG
    FMIN = float(os.environ.get('MODE_FMIN', FMIN)); EPS = float(os.environ.get('MODE_EPS', EPS)); GAP = float(os.environ.get('MODE_GAP', GAP))
    DIAG = os.environ.get('MODE_DIAG') == '1'
    if DIAG:
        import atexit; atexit.register(_report)
    os.environ['IPPAS_EXPORT'] = ''
    if _PREV is None: _PREV = trajopt.lifted_shooting_transcription
    trajopt.lifted_shooting_transcription = _wrapped
    _trx.lifted_shooting_transcription = _wrapped
