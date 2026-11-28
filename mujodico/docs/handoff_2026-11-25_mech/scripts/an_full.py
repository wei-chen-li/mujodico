"""Timeline of a full instrumented solve (lfddp_v_dump.py dump): one line per IP excursion / LFDDP segment with the
gripper-relative class of its last iterate (as census.py: FAR / ONE / SAME / STRAD), object tilt and shift, true metric.
usage: an_full.py <dump.pkl> <Task> <seed>"""
import sys, pickle
import numpy as np
import mechlib as M

path, name, seed = sys.argv[1], sys.argv[2], int(sys.argv[3])
t = M.T.TASKS[name](seed); m = t.model; nu = m.nu
k = M.setup(t)
PL = [i for i, (g1, g2) in enumerate(k['names']) if g1 in ('pad0', 'pad1')]
PR = [i for i, (g1, g2) in enumerate(k['names']) if g1 in ('padr0', 'padr1')]
a = int(m.jnt_qposadr[m.joint('cubeA').id])


def tilt(q):
  return np.degrees(np.arccos(np.clip(1 - 2 * (q[..., 1] ** 2 + q[..., 2] ** 2), -1, 1)))


def cls(X, T_MM=6.0):
  dist, frame, _ = M.kin(t, X)
  gl = dist[:, PL]; gr = dist[:, PR]
  gL = gl.min(1); gR = gr.min(1)
  ks = int(np.argmin(np.maximum(gL, gR)))
  nL = frame[ks, PL[int(gl[ks].argmin())], 0]; nR = frame[ks, PR[int(gr[ks].argmin())], 0]
  opp = -float(nL @ nR); g1, g2 = 1e3 * gL[ks], 1e3 * gR[ks]
  c = 'FAR' if min(1e3 * gL.min(), 1e3 * gR.min()) > T_MM else ('ONE' if max(g1, g2) > T_MM else ('SAME' if opp < 0.3 else 'STRAD'))
  return f'{c:5s} gL {g1:5.1f} gR {g2:5.1f} opp {opp:5.2f} @k{ks:2d}'


recs = pickle.load(open(path, 'rb'))
print(f'{name} s{seed}: {len(recs)} records')
seg = []; out = []
def flush():
  if not seg: return
  r0, r1 = seg[0], seg[-1]
  X = r1['X']
  rs = [float(r['r']) for r in seg if 'r' in r and np.isfinite(float(r['r']))]
  out.append(f"{r0['kind']:4s} its {int(r0['it']):3d}-{int(r1['it']):3d} sig {float(r1['sig']):.3g} | last: {cls(X)} | obj: dz {1e3 * (X[-1, a + 2] - X[0, a + 2]):5.1f} mm, shift {1e3 * np.linalg.norm(X[:, a:a + 2] - X[0, a:a + 2], axis=1).max():5.1f} mm, tilt max {tilt(X[:, a + 3:a + 7]).max():4.1f} | true r: " + (f'{min(rs):.4f}..{rs[-1]:.4f}' if rs else '-'))
  seg.clear()
last_r = None
for r in recs:
  kd = r['kind']
  if kd == 'ro':
    last_r = float(r['r_inc']); continue
  kd2 = 'ddp' if kd.startswith('ddp') else kd
  if seg and (('ddp' if seg[-1]['kind'].startswith('ddp') else seg[-1]['kind']) != kd2 or int(r['it']) <= int(seg[-1]['it']) or kd == 'ddp0'
              or float(r['sig']) != float(seg[-1]['sig'])):
    flush()
    if last_r is not None and out: out[-1] += f' | incumbent {last_r:.4f}'
  seg.append(r)
flush()
print('\n'.join(out))
