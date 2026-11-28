import os, sys, json
os.environ.setdefault('JAX_PLATFORMS', 'cpu')
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', 'handoff_2026-11-23_bench', 'scripts'))
import numpy as np, mujoco
import bench_tasks
from mujodico.examples import benchmark_ippas as B
TASKS = dict(getattr(B, 'TASKS', {})); TASKS.update(bench_tasks.TASKS)
def mk(name):
  if name in bench_tasks.TASKS: return bench_tasks.TASKS[name](0)
  return B.make_task(name, 0) if hasattr(B, 'make_task') else B._make(name, 0)
for name in ['GripperCubeLift', 'PushSphere2d', 'PushMultiSphere2d', 'PushSphere2dHard', 'PushBox2d', 'FingersSphere2dRandomized', 'AllegroPen']:
  try: t = mk(name)
  except Exception as e: print(name, 'ERR', repr(e)[:200]); continue
  m = t.model
  jv = sorted({m.nq + int(m.jnt_dofadr[int(m.actuator_trnid[i, 0])]) for i in range(m.nu) if m.actuator_trntype[i] == mujoco.mjtTrn.mjTRN_JOINT})
  Q = np.asarray(t.Q); R = np.asarray(t.R) if hasattr(t, 'R') else None
  qjv = np.diag(Q)[jv] if Q.ndim == 2 else Q[jv]
  print(name, 'H', getattr(t, 'horizon', None), 'dt', m.opt.timestep, 'njv', len(jv), 'Q_jv', np.round(qjv, 4), 'Qdiag max', float(np.max(np.diag(Q) if Q.ndim == 2 else Q)),
        'R', None if R is None else np.round(np.diag(R) if R.ndim == 2 else R, 5)[:4], 'kv', np.round(m.actuator_gainprm[:, 0][:4], 2), 'ctrlrange', np.round(m.actuator_ctrlrange[:2], 3).tolist())
