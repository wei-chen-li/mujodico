"""Corner landscape probe (2026-11-26): around the LAST first-exploration iterate of a cube census dump (pads stalled on one
face near its vertical edges), perturb the IP's controls along
   s  'advance': wrist xy target moved by s toward the cube along the stalled face's inward normal (pads wrap the edges)
   o  'open'   : both jaw targets opened by o
from stage k0 = (census stage - 8) on (5-stage ramp), roll out under the PLANNING law of this process (ROUND_* env as in the
run; smoothing sig of the dump) and under the TRUE law, and print per (s, o): planning metric, planning trajectory cost
(stage + R + terminal), true metric, census class and pad opposition (true normals) at the census stage, cube lift (mm).
usage: [ROUND_* env] an_land.py <dump.pkl> <seed> [s_list] [o_list]"""
import sys, os, pickle
import numpy as np
import mechlib as M
if float(os.environ.get('ROUND_G', '0') or 0) > 0:
  import round_patch; round_patch.apply()
import jax, jax.numpy as jp
from reloc_lms import LMS_KW
from mujodico.examples.methods import IppasLiftedMultipleShooting, util
sys.argv_saved = sys.argv; _a = sys.argv; sys.argv = [sys.argv[0]]
import lfddp_v_dump as LV
sys.argv = _a
from simtools import sim_true
T = M.T
path, seed = sys.argv[1], int(sys.argv[2])
S_L = [float(v) for v in (sys.argv[3] if len(sys.argv) > 3 else '-0.01,-0.005,0,0.005,0.01,0.015,0.02,0.025,0.03,0.035,0.04').split(',')]
O_L = [float(v) for v in (sys.argv[4] if len(sys.argv) > 4 else '-0.005,0,0.005,0.01').split(',')]
t = T.TASKS['GripperCubeLift'](seed); m = t.model; nu = m.nu; nq = m.nq
recs = [r for r in pickle.load(open(path, 'rb')) if r['kind'] == 'ip']
first = []
for r in recs:
  if first and int(r['it']) <= int(first[-1]['it']): break
  first.append(r)
rec = first[-1]; sig = float(rec['sig'])
U0 = np.asarray(rec['W'])[:, :nu]; Xip = np.asarray(rec['X'])
lms = IppasLiftedMultipleShooting(t, smoothing_schedule=[dict(smoothing=sig, iters=10, hess=[1.0, 0, 0], mu_init=1e-3, mu_min=1e-2)], max_iter=20, **LMS_KW)
S = LV.LFDDP(t, lms)
eps = jp.asarray(S.base * sig); x0 = jp.asarray(t.x_0)
k = M.setup(t); names = k['names']
PL = [i for i, (g1, g2) in enumerate(names) if g1 in ('pad0', 'pad1')]
PR = [i for i, (g1, g2) in enumerate(names) if g1 in ('padr0', 'padr1')]
a = T._qpos_adr(m, 'cubeA'); Qm = np.asarray(t.metric_Q); g = np.asarray(t.x_goal); qi = t.quaternion_w_idxs
Q, Qf, R, ur = (np.asarray(v) for v in (t.Q, t.Qf, t.R, t.u_ref))
def quat_R(q):
  w, x, y, z = q
  return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)], [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                   [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])
def cls(X):
  dist, frame, pos = M.kin(t, X)
  gl = dist[:, PL]; gr = dist[:, PR]; gL = gl.min(1); gR = gr.min(1)
  ks = int(np.argmin(np.maximum(gL, gR)))
  nL = frame[ks, PL[gl[ks].argmin()], 0]; nR = frame[ks, PR[gr[ks].argmin()], 0]; opp = -float(nL @ nR)
  g1, g2 = 1e3 * gL[ks], 1e3 * gR[ks]
  c = 'FAR' if min(1e3 * gL.min(), 1e3 * gR.min()) > 6 else 'ONE' if max(g1, g2) > 6 else ('SAME' if opp < 0.3 else 'STRAD')
  return c, opp, ks, pos[ks, PL[gl[ks].argmin()]], pos[ks, PR[gr[ks].argmin()]]
c0, opp0, ks0, pL, pR = cls(Xip)
cen = Xip[ks0, a:a + 3]; Rc = quat_R(Xip[ks0, a + 3:a + 7])
mid = 0.5 * (pL + pR) - cen; ml = Rc.T @ mid; ax = int(np.argmax(np.abs(ml[:2])))
nf = Rc[:, ax] * np.sign(ml[ax]); nf[2] = 0; nf /= np.linalg.norm(nf)
_d, _, _ = M.kin(t, Xip); _both = np.maximum(_d[:, PL].min(1), _d[:, PR].min(1))
k0 = int(np.argmax(_both < 0.006)) if (_both < 0.006).any() else max(0, ks0 - 8)   # first stage with both jaws within 6 mm
N = U0.shape[0]
ramp = np.clip((np.arange(N) - k0) / 5.0, 0, 1)[:, None]
print(f'seed {seed} {os.path.basename(path)} it {int(rec["it"])} sig {sig:g} ROUND {os.environ.get("ROUND_MODE")}/{os.environ.get("ROUND_G")}: IP iterate class {c0} opp {opp0:.2f} '
      f'stage {ks0}; pads on face {"+" if ml[ax] > 0 else "-"}{"xy"[ax]}, inward normal {np.round(-nf, 2)}; k0 {k0}')
def Jtraj(X, U):
  s = sum(util.state_cost(Q, g, x, qi) for x in X[:-1]) + util.state_cost(Qf, g, X[-1], qi)
  return float(s + np.einsum('ki,ij,kj->', U - ur, R, U - ur))
X0, _ = S._roll(x0, jp.asarray(U0), eps); X0 = np.asarray(X0)
print(f'consistency: IP iterate vs planning rollout of its controls: max |dx| cube {1e3 * np.abs(X0[:, a:a + 3] - Xip[:, a:a + 3]).max():.1f} mm, '
      f'class of rollout {cls(X0)[0]}')
print('   s(mm)  o(mm) | plan r   plan J   class  opp  lift | true r  class  opp  lift')
for o in O_L:
  for s in S_L:
    U = U0.copy(); U[:, 0:2] += s * ramp * (-nf[:2]); U[:, 6:8] += o * ramp
    U = np.clip(U, m.actuator_ctrlrange[:, 0], m.actuator_ctrlrange[:, 1])
    Xp, _ = S._roll(x0, jp.asarray(U), eps); Xp = np.asarray(Xp)
    Xt = sim_true(t, U)
    cp = cls(Xp); ct = cls(Xt)
    print(f'{1e3 * s:7.1f} {1e3 * o:6.1f} | {util.state_cost(Qm, g, Xp[-1], qi):7.4f} {Jtraj(Xp, U):8.2f} {cp[0]:6s} {cp[1]:5.2f} {1e3 * (Xp[:, a + 2].max() - Xp[0, a + 2]):5.1f} | '
          f'{util.state_cost(Qm, g, Xt[-1], qi):7.4f} {ct[0]:6s} {ct[1]:5.2f} {1e3 * (Xt[:, a + 2].max() - Xt[0, a + 2]):5.1f}', flush=True)
