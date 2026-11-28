import sys, os, json, time, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from mujodico.examples.benchmark_ippas import make_task
from mujodico.examples.methods import IppasLiftedMultipleShooting
import hard_tasks  # noqa
T, seed = sys.argv[1], int(sys.argv[2]); extra = json.loads(sys.argv[3]) if len(sys.argv) > 3 else []
H3 = json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'H3.json')))
H3['starts'] = H3['starts'] + extra
task = make_task(T, seed)
m = IppasLiftedMultipleShooting(task, **H3)
init = {'xs': np.tile(task.x_0, (task.horizon + 1, 1)), 'us': np.zeros((task.horizon, task.nu))}
for mode in ['seq', 'batch', 'seq', 'batch']:
  m.batch_starts = mode == 'batch'
  tic = time.perf_counter(); r = m.solve(init, verbose=False); t = time.perf_counter() - tic
  xt = m.rollout(task.x_0, r['us'], 0.0)[0]
  from mujodico.examples.methods import util
  g = float(util.state_cost(task.Q, task.x_goal, xt[-1], task.quaternion_w_idxs))
  print(json.dumps(dict(mode=mode, time=round(t, 1), true_goal=round(g, 4), used=m.start_used,
        summ=[(round(q['objective'], 4), q['returned']) for q in m.start_summary])), flush=True)
