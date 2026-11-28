import sys, os, pickle
os.environ['JAX_PLATFORMS'] = 'cpu'
H = 'mujodico/docs'
for d in ('handoff_2026-11-23_bench/scripts', 'handoff_2026-11-24_pace/scripts', 'handoff_2026-11-22/scripts', 'handoff_2026-11-14/followup/scripts', 'handoff_2026-11-25_mech/scripts'):
    sys.path.insert(0, os.path.join(H, d))
import numpy as np, mujoco
import bench_tasks as T
import mech_tasks  # noqa
name = 'AllegroBarLift'
for lab in sys.argv[1:]:
  for seed in range(0, 6):
    p = f'{H}/handoff_2026-11-25_mech/results/al/{lab}_{seed}.pkl'
    if not os.path.exists(p): continue
    recs = [r for r in pickle.load(open(p, 'rb')) if r['kind'] == 'ip']
    first = []
    for r in recs:
        if first and int(r['it']) <= int(first[-1]['it']): break
        first.append(r)
    t = T.TASKS[name](seed); m = t.model; nq = m.nq; nu = m.nu
    if seed == 0:
        print('nu', nu, 'actuators', [m.actuator(i).name for i in range(nu)])
        print('R diag', np.diag(np.asarray(t.R)).round(4).tolist())
    X = np.asarray(first[-1]['X']); W = np.asarray(first[-1]['W']); U = W[:, :nu]
    jadr = [int(m.jnt_qposadr[m.actuator_trnid[i, 0]]) for i in range(nu)]
    dq = np.abs(X[:, jadr] - np.asarray(t.x_0)[jadr]).max(0)
    du = np.abs(U).max(0)
    print(f"{lab} s{seed} n_ip {int(first[-1]['it'])} max|dq| wrist xyz (mm) {np.round(1e3*dq[:3],1).tolist()} wrist rot (deg) {np.degrees(dq[3:6]).round(1).tolist()} "
          f"| finger joints (deg): {np.degrees(dq[6:]).round(0).astype(int).tolist()}")
