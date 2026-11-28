"""Allegro thumb diagnostic (2026-11-26): at the last iterate of the FIRST exploration of an AllegroBarLift dump, per finger:
gap to the bar, lifted normal force on the bar contact, and the generalized force tau = J^T f that the PLANNING contact
force (object side reaction on the finger) puts on each finger joint; thumb joint positions vs their limits; and the
witness plan's thumb joints for comparison.  usage: an_thumb.py <dump.pkl> <seed>"""
import sys, pickle
import numpy as np, mujoco
import mechlib as M
T = M.T
path, seed = sys.argv[1], int(sys.argv[2])
t = T.TASKS['AllegroBarLift'](seed); m = t.model; nu = m.nu; nq = m.nq
k = M.setup(t)
recs = pickle.load(open(path, 'rb'))
first = []
for r in recs:
  if r['kind'] != 'ip': break
  first.append(r)
rec = first[-1]
X = np.asarray(rec['X']); C = np.asarray(rec['W'])[:, nu:]
F = M.world_forces(t, X, C)
gid = k['geom']
bar_rows = [i for i, (a, b) in enumerate(k['names']) if a == 'bar']
def body_of(g): return m.body(int(m.geom_bodyid[g])).name
lab = {i: body_of(gid[i][1]) for i in bar_rows}
fj = {f: [m.joint(f'{f}j{i}').id for i in range(4)] for f in ('ff', 'mf', 'rf', 'th')}
d = mujoco.MjData(m)
print(f'seed {seed} first exploration: {len(first)} ip records, last it {int(rec["it"])}, r {float(rec["r"]):.3f}, status {rec.get("status")}')
print('bar contact rows ->', lab)
N = X.shape[0] - 1
tau_sum = {f: np.zeros(4) for f in fj}; fn_sum = {}
for kk in range(N):
  d.qpos[:] = X[kk, :nq]; mujoco.mj_forward(m, d)
  for i in bar_rows:
    f_obj = F['Fn'][kk, i] + F['Ft'][kk, i]   # force on geom2? (convention: as applied by the constraint on geom2)
    g2 = int(gid[i][1]); b = int(m.geom_bodyid[g2])
    jp_ = np.zeros((3, m.nv)); mujoco.mj_jac(m, d, jp_, None, F['pos'][kk, i], b)
    tau = jp_.T @ f_obj
    nm = lab[i]
    for f, js in fj.items():
      if nm.startswith(f):
        tau_sum[f] += np.array([tau[m.jnt_dofadr[j]] for j in js])
    fn_sum[nm] = fn_sum.get(nm, 0) + F['fn'][kk, i]
mind = {lab[i]: 1e3 * F['dist'][:, i].min() for i in bar_rows}
print('min gap (mm):', {k_: round(v, 1) for k_, v in mind.items()})
print('sum normal force over stages (N):', {k_: round(v, 3) for k_, v in fn_sum.items()})
print('sum over stages of tau = J^T f on finger joints (N m), [j0 j1 j2 j3]:')
for f in fj: print(' ', f, np.round(tau_sum[f], 4))
th = [m.jnt_qposadr[j] for j in fj['th']]
print('thumb joints over the plan (start / mid / end):', np.round(X[[0, N // 2, N], :][:, th], 2).tolist())
print('thumb ranges:', np.round(m.jnt_range[fj['th']], 2).tolist())
try:
  import witnesses as W
  from simtools import sim_true
  us = W.WITNESS['AllegroBarLift'](t); Xw = sim_true(t, us)
  print('witness thumb joints (start / mid / end):', np.round(Xw[[0, len(Xw) // 2, -1], :][:, th], 2).tolist())
except Exception as e:
  print('witness unavailable', repr(e))
