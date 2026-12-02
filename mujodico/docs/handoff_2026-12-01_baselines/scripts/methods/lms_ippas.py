"""LMS + IP-PAS (Li & Chou, arXiv 2611.28512), official implementation = this repository's IppasLiftedMultipleShooting.

Configuration of the paper (examples/benchmark_ippas.py): default IppasLiftedMultipleShooting (Gauss-Newton, smoothing
scale 0.01, mu_min 1e-2, watchdog off), zero-control / linear-state initial guess, 150 iterations.  No fidelity cycles,
LPEC, discovery components, or true-law selection: the returned plan is the solver's final iterate.

opts: iterations (150), any IppasLiftedMultipleShooting keyword / IpPasOptions override.
"""
import numpy as np


class _LMS:
  def __init__(self, task_name, opts):
    self.opts = dict(opts)
    self.iters = int(self.opts.pop('iterations', 150))
    self.m = None

  def solve(self, task, seed):
    from mujodico.examples.methods import IppasLiftedMultipleShooting
    if self.m is None:
      self.m = IppasLiftedMultipleShooting(task, max_iter=self.iters, **self.opts)
    else:
      self.m.update(task)
    r = self.m.solve({'xs': task.xs_init, 'us': task.us_init}, iterations=self.iters, verbose=False)
    from mujodico.examples.methods import util
    plan_goal = float(util.state_cost(task.Q, task.x_goal, np.asarray(r['xs'][-1]), task.quaternion_w_idxs))
    return dict(us=np.asarray(r['us']), info=dict(status=r['status'], iterations=int(r['iterations']),
                                                  plan_goal=plan_goal))


def make(task_name, opts):
  return _LMS(task_name, opts)
