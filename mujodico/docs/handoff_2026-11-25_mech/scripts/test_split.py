"""U-B-ii: with ROUND_SPLIT=1 the LFDDP model (margin + 1e-9) has the true law (vs the unpatched planning model: ~1e-9),
the IP model (margin 0.01) the blurred one.  Along the witness of GripperCubeLift s8 and an N2 hand-off plan."""
import os
os.environ.update(ROUND_SPLIT='1', ROUND_G='1', ROUND_MODE='normal', ROUND_GJ='0', IPPAS_EXPORT='')
import numpy as np, jax, jax.numpy as jp
import mechlib as M, round_patch as RP, witnesses as W, pickle
from reloc_lms import LMS_KW
from simtools import sim_true
from mujodico.examples.methods import IppasLiftedMultipleShooting
from mujodico.mjx._src import collision_driver as CD
from mujodico.mjx._src.types import GeomType
K = (GeomType.SPHERE, GeomType.BOX); ORIG = CD._COLLISION_FUNC[K]
t = M.T.TASKS['GripperCubeLift'](8)
Us = [W.WITNESS['GripperCubeLift'](t), np.asarray([r for r in pickle.load(open('../results/en/N2_8.pkl', 'rb')) if r['kind'] == 'ddp0'][0]['U'])]
def laws():
  out = {}
  for key, kw in (('ip', LMS_KW), ('ddp', dict(LMS_KW, far_field_margin=LMS_KW['far_field_margin'] + 1e-9))):
    tr = IppasLiftedMultipleShooting(t, **kw).transcription; nu = t.model.nu; ncf = tr.nw - nu
    out[key] = jax.jit(jax.vmap(lambda x, u, e, tr=tr, ncf=ncf: -tr.stage_equality(x, jp.concatenate([u, jp.zeros(ncf)]), None, e), (0, 0, None))), float(tr.contact_smoothing)
  return out
# the transcription is cached per task model: install the patch BEFORE the first build, compare ddp vs ip in one process
CD._COLLISION_FUNC[K] = RP.make_collider(ORIG, RP._env()); L1 = laws(); L0 = L1
for us in Us:
  X = sim_true(t, us)
  for sig in (1.0, 1e-3):
    f = lambda L, k: np.asarray(L[k][0](jp.asarray(X[:-1]), jp.asarray(us), L[k][1] * sig))
    a, b = f(L1, 'ddp'), f(L1, 'ip'); sc = np.abs(a).max()
    print(f'sig {sig:g}: |law_ddp - law_ip| = {np.abs(a - b).max():.2e} (max force {sc:.2f})', flush=True)
