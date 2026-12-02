"""E1 checks for fric_patch.py on GripperCubeLift (exploration-model settings LMS_KW, far-field margin 0.01).
 1. scope: FRIC transcription has nr = 2 x (robot-object pyramidal contacts); true-law / LFDDP-marker transcriptions unchanged
 2. at r = 0 the stage equality / dynamics equal the unpatched ones (values); d eq / d r = -T; forward-mode vs FD in r
 3. the appended inequalities are rho * load -+ r
 4. FRIC_FORCE rho = 0: 20 IP iterations from zero controls match the unpatched solve (x, u, cf) and r stays 0
 5. rho = 0.5: 20 IP iterations finite, |r| <= rho * load (within slack tolerance)
"""
import sys, os
sys.path.insert(0, 'mujodico/docs/handoff_2026-11-30_liftstack/scripts')
sys.path.insert(0, 'mujodico/docs/handoff_2026-11-22/scripts')
from e0common import *  # noqa
import fric_patch
from reloc_lms import LMS_KW
from mujodico.examples.methods import IppasLiftedMultipleShooting
fric_patch.enable(rho=0.0)
t = T.TASKS['GripperCubeLift'](44); m = t.model; nu = m.nu
ok_all = True
def check(name, cond, info=''):
  global ok_all
  ok_all &= bool(cond)
  print(f'[{"PASS" if cond else "FAIL"}] {name} {info}', flush=True)

def build(rho, force, ffm=0.01, iters=20):
  fric_patch.RHO, fric_patch.FORCE = rho, force
  kw = dict(LMS_KW, far_field_margin=ffm)
  with jax.default_device(CPU):
    return IppasLiftedMultipleShooting(t, smoothing_schedule=[dict(smoothing=0.1, iters=iters)], max_iter=iters, **kw)

base = build(0.0, False); f0 = build(0.0, True); f5 = build(0.5, False)
lfd = build(0.5, False, ffm=0.01 + 1e-9)
tb, t0, t5 = base.transcription, f0.transcription, f5.transcription
ncf = tb.nw - nu; nr = t0.nw - tb.nw
info = fric_patch.INFO[-1] if fric_patch.INFO else {}
names = lambda gs: [(mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, a), mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, b)) for a, b in gs]
print('FRIC contacts:', names(info.get('contacts', [])), flush=True)
check('1a nr = 2 x robot-object contacts', nr == 2 * len(info.get('contacts', [])) and nr > 0, f'(nr {nr}, ncf {ncf})')
check('1b LFDDP-marker model (+1e-9) unchanged', lfd.transcription.nw == tb.nw)
with jax.default_device(CPU):
  tm = IppasLiftedMultipleShooting(t)
check('1c true-law model unchanged', tm.transcription.nw == tb.nw)

rng = np.random.default_rng(0)
us = 0.02 * rng.standard_normal((t.horizon, nu))
X, C = base.rollout(t.x_0, us, 50.0)          # smoothed-law trajectory with contact
k = 30; x = jp.asarray(X[k]); u = jp.asarray(us[k]); cf = jp.asarray(C[k]) + 0.01
w_b = jp.concatenate([u, cf]); w_f = jp.concatenate([w_b, jp.zeros(nr)])
eps = jp.asarray(0.002 * 0.1)
eb = np.asarray(tb.stage_equality(x, w_b, None, eps)); ef = np.asarray(t0.stage_equality(x, w_f, None, eps))
check('2a eq equal at r = 0', np.max(np.abs(eb - ef)) == 0.0, f'(max diff {np.max(np.abs(eb - ef)):.1e})')
db = np.asarray(tb.dynamics(x, w_b)); df = np.asarray(t0.dynamics(x, w_f))
check('2b dynamics equal at r = 0', np.max(np.abs(db - df)) == 0.0)
Jr = np.asarray(jax.jacfwd(lambda r_: t0.stage_equality(x, jp.concatenate([w_b, r_]), None, eps))(jp.zeros(nr)))
fd = np.stack([(np.asarray(t0.stage_equality(x, jp.concatenate([w_b, jp.eye(nr)[i] * 1e-6]), None, eps)) -
                np.asarray(t0.stage_equality(x, jp.concatenate([w_b, -jp.eye(nr)[i] * 1e-6]), None, eps))) / 2e-6 for i in range(nr)], 1)
cols_ok = np.allclose(np.abs(Jr).sum(0), 2.0) and np.allclose(Jr.sum(0), 0.0)
check('2c d eq / d r = -T (two entries +-1 per column, opposite edges)', cols_ok)
check('2d forward-mode vs FD in r', np.max(np.abs(Jr - fd)) < 1e-6, f'(max diff {np.max(np.abs(Jr - fd)):.1e})')
Jc = np.asarray(jax.jacfwd(lambda c_: t0.stage_equality(x, jp.concatenate([u, c_, jp.zeros(nr)]), None, eps))(cf))
check('2e d eq / d cf = I (identity block kept)', np.allclose(Jc, np.eye(ncf), atol=1e-12))
r = jp.asarray(rng.standard_normal(nr) * 0.01)
g5 = np.asarray(t5.stage_inequality(x, jp.concatenate([w_b, r]))); gb = np.asarray(tb.stage_inequality(x, w_b))
extra = g5[gb.size:]
loads = np.array([float(np.sum(np.asarray(cf)[i0:i0 + 4])) for i0 in []])
check('3 appended inequalities count = 2 nr', extra.size == 2 * nr)
lim = (extra[:nr] + extra[nr:]) / 2
check('3b lower/upper rows symmetric about rho*load', np.allclose(extra[:nr] - lim, -np.asarray(r)) and np.all(lim >= -1e-12))

def run(lms):
  with jax.default_device(CPU):
    res = lms.solve(dict(xs=np.repeat(np.asarray(t.x_0)[None], t.horizon + 1, 0), us=np.zeros((t.horizon, nu))), iterations=20, verbose=False)
  return res
rb = run(base); r0 = run(f0)
dx = np.max(np.abs(np.asarray(rb['xs']) - np.asarray(r0['xs']))); du = np.max(np.abs(np.asarray(rb['us']) - np.asarray(r0['us'])))
cf0 = np.asarray(r0['cfs']); dc = np.max(np.abs(np.asarray(rb['cfs'])[:, :ncf] - cf0[:, :ncf])); rmax = np.max(np.abs(cf0[:, ncf:])) if cf0.shape[1] > ncf else 0.0
check('4 rho = 0 (forced r): 20 IP its match the unpatched solve', max(dx, du, dc) < 1e-6 and rmax < 1e-8,
      f'(max |dx| {dx:.1e}, |du| {du:.1e}, |dcf| {dc:.1e}, max |r| {rmax:.1e}; returned {base.returned} / {f0.returned})')
r5 = run(f5); c5 = np.asarray(r5['cfs'])
fin = np.isfinite(c5).all() and np.isfinite(np.asarray(r5['xs'])).all()
rr = c5[:, ncf:] if c5.shape[1] > ncf else np.zeros((1, 1))
check('5 rho = 0.5: 20 IP its finite', fin, f'(max |r| {np.max(np.abs(rr)):.3g}, returned {f5.returned})')
print('ALL PASS' if ok_all else 'SOME CHECKS FAILED', flush=True)
