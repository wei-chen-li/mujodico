"""Per-iterate summary of a solver dump (lfddp_v_dump.py, DUMP=...pkl): how does the object get its lift?
For every dumped iterate (lifted IP read-outs, LFDDP iterates) the lifted forces C are mapped to world forces on object A:
  pad normal (vertical / horizontal parts), pad friction (vertical), table support; plus pad gaps and contact heights.
usage: an_dump.py <dump.pkl> <Task> <seed> [--stages it]   (--stages: print the per-stage table of DDP iterate `it`)"""
import sys, pickle
import numpy as np
import mechlib as M

path, name, seed = sys.argv[1], sys.argv[2], int(sys.argv[3])
t = M.T.TASKS[name](seed); m = t.model; nu = m.nu; nq = m.nq
k = M.setup(t)
a = int(m.jnt_qposadr[m.joint('cubeA').id]); w = int(m.jnt_qposadr[m.joint('wx').id])
jl, jr = int(m.jnt_qposadr[m.joint('jl').id]), int(m.jnt_qposadr[m.joint('jr').id])
PADS = [i for i, (g1, g2) in enumerate(k['names']) if g1.startswith('pad')]
TAB = [i for i, (g1, g2) in enumerate(k['names']) if g1 == 'table' and g2 in ('cubeA', 'capA_f0', 'capA_f1', 'capA_f2', 'capA_f3')
       or (g1 == 'table' and g2.startswith('cubeA'))]
W = 0.1 * 9.81


def tilt(q):
  return np.degrees(np.arccos(np.clip(1 - 2 * (q[..., 1] ** 2 + q[..., 2] ** 2), -1, 1)))


def summarize(X, C):
  F = M.world_forces(t, X, C)
  fnz = F['Fn'][:, PADS, 2]; ftz = F['Ft'][:, PADS, 2]          # vertical pad forces on the object
  fnh = np.linalg.norm(F['Fn'][:, PADS, :2].sum(1), axis=1)     # net horizontal normal push of the 4 pads
  tabz = F['Fn'][:, TAB, 2].sum(1)
  z = X[:, a + 2]; d = F['dist'][:, PADS]
  return dict(F=F, fnz=fnz, ftz=ftz, fnh=fnh, tabz=tabz, z=z, d=d)


def cz_rel(X, F):   # pad contact-sphere centre height relative to the object centre (object frame z), per pad
  import mujoco
  d = mujoco.MjData(m); out = []
  ids = [m.geom(n).id for n in ('pad0', 'pad1', 'padr0', 'padr1')]
  for x in X:
    d.qpos[:] = x[:nq]; mujoco.mj_kinematics(m, d)
    R = d.xmat[m.body('cubeA').id].reshape(3, 3); c = d.xpos[m.body('cubeA').id]
    out.append([(R.T @ (d.geom_xpos[i] - c)) for i in ids])
  return np.array(out)


recs = pickle.load(open(path, 'rb'))
print(f'{name} s{seed}: {len(recs)} records; pads {[k["names"][i][0] for i in PADS]}; table rows {TAB}')
print('kind it sig | r(true) | zmax(mm) zfin(mm) tiltmax | impulse/W over stages: padN_z padF_z | min gap per pad (mm) | at peak-lift stage: k, pad heights rel centre (mm), n_z')
stages_it = int(sys.argv[sys.argv.index('--stages') + 1]) if '--stages' in sys.argv else None
r_last = None
for rec in recs:
  kind = rec['kind']
  if kind == 'ro':
    r_last = float(rec['r']); print(f'      read-out it {int(rec["it"])}: true r {r_last:.4f} (incumbent {float(rec["r_inc"]):.4f})'); continue
  X = rec['X']; C = rec['W'][:, nu:] if kind == 'ip' else rec['C']
  s = summarize(X, C)
  z0 = X[0, a + 2]
  lift = (s['fnz'] + s['ftz']).sum(1)
  kp = int(np.argmax(lift)); P = cz_rel(X[kp:kp + 1], s['F'])[0]
  nz = s['F']['frame'][kp, PADS, 0, 2]
  r = float(rec['r']) if 'r' in rec else float('nan')
  print(f'{kind:4s} {int(rec["it"]):3d} {float(rec["sig"]):.3g} | {r:7.4f} | {1e3 * (X[:, a + 2].max() - z0):6.1f} {1e3 * (X[-1, a + 2] - z0):6.1f} {tilt(X[:, a + 3:a + 7]).max():5.1f} | '
        f'{s["fnz"].sum() / W:6.2f} {s["ftz"].sum() / W:6.2f} | {np.round(1e3 * s["d"].min(0), 1)} | k{kp} z {np.round(1e3 * P[:, 2], 0)} nz {np.round(nz, 2)}')
  if stages_it is not None and kind.startswith('ddp') and int(rec['it']) == stages_it:
    P = cz_rel(X[:-1], s['F'])
    print('  k | obj z(mm) tilt | wrist z  jl jr (mm) | pad gaps (mm) | pad z rel centre (mm) | pad fn (N) | padN_z padF_z tab_z (N) | horiz pushN')
    for kk in range(len(X) - 1):
      print(f'  {kk:2d} | {1e3 * (X[kk, a + 2] - z0):6.1f} {tilt(X[kk, a + 3:a + 7]):5.1f} | {1e3 * X[kk, w + 2]:6.1f} {1e3 * X[kk, jl]:5.1f} {1e3 * X[kk, jr]:5.1f} | '
            f'{np.round(1e3 * s["d"][kk], 1)} | {np.round(1e3 * P[kk, :, 2], 0)} | {np.round(s["F"]["fn"][kk, PADS], 2)} | '
            f'{s["fnz"][kk].sum():6.2f} {s["ftz"][kk].sum():6.2f} {s["tabz"][kk]:6.2f} | {s["fnh"][kk]:5.2f}')
