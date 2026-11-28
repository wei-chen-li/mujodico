"""Task variants for round 3 (2026-11-28, handoff_2026-11-28_r3).  Imported by plfv_dump.py after fix_tasks.
  <PlanningModel>Sticky<k>   the table's sliding friction = k with geom priority 1 (every table contact uses it: cube A's AND cube B's
                             corner spheres) -- PLANNING model only (PLAN_MODEL=..., PLAN_STAGE=2: the BLUR_SCHED early stage).
Why (NOTES.md section 3): in the true model a one-jaw push slides A toward its xy goal (93% of the stack cost); with mu >= 1 a push
tips A instead (cube geometry), and replaying the stored push plans in the mu = 2..20 model gives 1.8-5.6 instead of 0.28-0.38
(start 6.26).  A grasp-and-carry plan is unaffected (A is in the air).  Removes the push descent direction, keeps the solution."""
import mujoco
import bench_tasks as T
import fix_tasks as FX
import diag_tasks as DT


def sticky(base, mu, tag=None):
  class _S(base):
    STICKY_MU = mu

    def __init__(self, seed=0):
      super().__init__(seed)
      m = self.model; g = m.geom('table').id
      m.geom_friction[g, 0] = self.STICKY_MU; m.geom_priority[g] = 1
  _S.__name__ = _S.__qualname__ = base.__name__ + (tag or f'Sticky{mu:g}')
  _S.__doc__ = f'{base.__name__} with table sliding friction {mu} (priority 1) -- planning model (2026-11-28 r3).'
  return T.register(_S)


for _mu in (2, 5):
  globals()[f'GripperCubeStackSymHM03Sticky{_mu}'] = sticky(FX.GripperCubeStackSymHM03, _mu)
  globals()[f'GripperCubeCarryM03HSticky{_mu}'] = sticky(T.TASKS['GripperCubeCarryM03H'], _mu)
