"""E1 check 4 follow-up: divergence of the forced-r rho = 0 FRIC IP path from the unpatched path after 1, 2, 3, 5, 10 IP
iterations (same start).  A plumbing error shows at iteration 1; IP-path drift (extra slack-backed rows change mu updates /
fraction-to-boundary) starts small and grows."""
import sys
sys.path.insert(0, 'mujodico/docs/handoff_2026-11-30_liftstack/scripts'); sys.path.insert(0, 'mujodico/docs/handoff_2026-11-22/scripts')
from e0common import *  # noqa
import fric_patch
from reloc_lms import LMS_KW
from mujodico.examples.methods import IppasLiftedMultipleShooting
fric_patch.enable(rho=0.0)
t = T.TASKS['GripperCubeLift'](44); nu = t.model.nu
def build(force):
  fric_patch.RHO, fric_patch.FORCE = 0.0, force
  with jax.default_device(CPU):
    return IppasLiftedMultipleShooting(t, smoothing_schedule=[dict(smoothing=0.1, iters=10)], max_iter=10, **LMS_KW)
base, f0 = build(False), build(True)
ncf = base.transcription.nw - nu
init = dict(xs=np.repeat(np.asarray(t.x_0)[None], t.horizon + 1, 0), us=np.zeros((t.horizon, nu)))
for it in (1, 2, 3, 5, 10):
  base.smoothing_schedule = [dict(smoothing=0.1, iters=it)]; f0.smoothing_schedule = [dict(smoothing=0.1, iters=it)]
  with jax.default_device(CPU):
    rb = base.solve(init, iterations=it, verbose=False); r0 = f0.solve(init, iterations=it, verbose=False)
  dx = np.max(np.abs(np.asarray(rb['xs']) - np.asarray(r0['xs']))); du = np.max(np.abs(np.asarray(rb['us']) - np.asarray(r0['us'])))
  dc = np.max(np.abs(np.asarray(rb['cfs'])[:, :ncf] - np.asarray(r0['cfs'])[:, :ncf])); rr = np.max(np.abs(np.asarray(r0['cfs'])[:, ncf:]))
  print(f'iterations {it:2d} (returned {base.returned} / {f0.returned}, phases {[p_.get("its", p_.get("iterations")) for p_ in getattr(base, "phases", [])]}): max |dx| {dx:.2e}  |du| {du:.2e}  |dcf| {dc:.2e}  max |r| {rr:.1e}', flush=True)
