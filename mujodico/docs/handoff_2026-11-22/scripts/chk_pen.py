import sys, numpy as np, mujoco
H_ = '/storage/ice1/5/3/gchou3/mujodico-dev/mujodico_transfer_2026-11-24/mujodico-main-dev/mujodico/docs'
sys.path.insert(0, H_ + '/handoff_2026-11-22/scripts'); sys.path.insert(0, H_ + '/handoff_2026-11-14/followup/scripts')
from mujodico.examples.benchmark_ippas import make_task
from mujodico.examples.methods import IppasLiftedMultipleShooting, util
import hard_tasks, extra_tasks  # noqa
task = make_task('AllegroPen', 0)
tm = IppasLiftedMultipleShooting(task)
m = task.model
Qd = np.diag(np.asarray(task.Q)); idx = np.nonzero(Qd)[0]
print('weighted state idx', idx, 'weights', Qd[idx], 'goal', np.round(np.asarray(task.x_goal)[idx], 3))
for f in sys.argv[1:]:
  X, _ = tm.rollout(task.x_0, np.load(f)['us'], 0.0)
  X = np.asarray(X)
  g = float(util.state_cost(task.Q, task.x_goal, X[-1], task.quaternion_w_idxs))
  # pen free joint: find the body with a free joint
  jf = [j for j in range(m.njnt) if m.jnt_type[j] == mujoco.mjtJoint.mjJNT_FREE][0]; a = m.jnt_qposadr[jf]
  z = X[:, a + 2]
  lift = next((k for k in range(len(z)) if z[k] > z[0] + 0.01), None)
  print(f.split('/')[-1], 'true goal %.4f' % g, 'pen xyz start', np.round(X[0, a:a+3], 3), 'end', np.round(X[-1, a:a+3], 3), 'max z %.3f' % z.max(), 'first step >1cm lift', lift)
