"""Along the lifted-IP iterates of the first exploration: pad forces on object A in the lifted plan (stages 40-49 mean):
sum of the 4 pad normal forces (N), net horizontal pad force (N), 'push fraction' = net / sum, mean pad gap (mm).
usage: an_push.py <dump.pkl> <Task> <seed>"""
import sys, pickle
import numpy as np
import mechlib as M
path, name, seed = sys.argv[1], sys.argv[2], int(sys.argv[3])
t = M.T.TASKS[name](seed); m = t.model; nu = m.nu
k = M.setup(t)
PADS = [i for i, (g1, g2) in enumerate(k['names']) if g1.startswith('pad')]
recs = [r for r in pickle.load(open(path, 'rb')) if r['kind'] == 'ip']
first = []
for r in recs:
  if first and int(r['it']) <= int(first[-1]['it']): break
  first.append(r)
print(f'{name} s{seed}:  it | sum pad normal force (N) | net horizontal (N) | push fraction | pad gaps (mm) L,R')
for r in first:
  X = r['X']; C = r['W'][:, nu:]
  F = M.world_forces(t, X, C)
  sl = slice(40, 50)
  Ftot = (F['Fn'][sl][:, PADS] + F['Ft'][sl][:, PADS]).sum(1)            # (10, 3) total pad force on the object
  fn = F['fn'][sl][:, PADS].sum(1)
  net = np.linalg.norm(Ftot[:, :2], axis=1)
  g = 1e3 * F['dist'][sl][:, PADS].mean(0)
  print(f'  {int(r["it"]):3d} | {fn.mean():6.3f} | {net.mean():6.3f} | {net.mean() / max(fn.mean(), 1e-9):5.2f} | {min(g[0], g[1]):5.1f} {min(g[2], g[3]):5.1f}')
