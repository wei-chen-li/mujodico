"""E0b: classify the stalls of saved one-start plans (true-law rollout of the returned controls).
usage: e0b_stall.py <Task> <plan_dir> <label> [out.jsonl]"""
import os, sys, json, glob
import numpy as np, jax, jax.numpy as jp
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, '/storage/ice1/5/3/gchou3/mujodico-dev/mujodico_transfer_2026-11-24/mujodico-main-dev/mujodico/docs/handoff_2026-11-14/followup/scripts')
from mujodico import mjx
from mujodico.examples.benchmark_ippas import make_task
from mujodico.examples.methods import util
import hard_tasks  # noqa
from reloc_lms import RelocLMS

def stall_step(c, frac=0.05):
  """First t after which no later state improves the goal cost by more than frac of c_t."""
  tail_min = np.minimum.accumulate(c[::-1])[::-1]
  for t in range(len(c) - 1):
    if tail_min[t + 1] >= (1 - frac) * c[t]:
      return t
  return len(c) - 1



if __name__ == '__main__':
  name, pdir, label = sys.argv[1:4]
  out = sys.argv[4] if len(sys.argv) > 4 else None
  files = sorted(glob.glob(f'{pdir}/{label}_{name}_*.npz'), key=lambda f: int(f.rsplit('_', 1)[1][:-4]))
  R = None


  for f in files:
    seed = int(f.rsplit('_', 1)[1][:-4])
    task = make_task(name, seed)
    if R is None:
      R = RelocLMS(task)
      m = task.model; nq = m.nq
      mo = mjx.put_model(m, impl='jax', contact_approximation=task.contact_approx, contact_smoothing=1e-3)
      d0 = mjx.make_data(mo, impl=mo.impl)
      dist_fn = jax.jit(jax.vmap(lambda x: mjx.fwd_position(mo, d0.replace(qpos=x[:nq]))._impl.contact.dist))
      lim = [j for j in range(m.njnt) if m.jnt_limited[j] and j in set(R.qa.tolist()) | set()]
      jids = [int(m.actuator_trnid[a, 0]) for a in range(m.nu)]
      lo = np.array([m.jnt_range[j, 0] for j in jids]); hi = np.array([m.jnt_range[j, 1] for j in jids])
      limited = np.array([bool(m.jnt_limited[j]) for j in jids])
    else:
      R.update(task)
    z = np.load(f)
    us = z['us']
    X, _ = R.roll(task.x_0, us, None, 0.0, full=True)
    sc = lambda x: float(util.state_cost(task.Q, task.x_goal, x, task.quaternion_w_idxs))
    c = np.array([sc(x) for x in X])
    tg = c[-1]
    ts = stall_step(c)
    dist = np.asarray(dist_fn(jp.asarray(X)))
    touch = dist < 1e-3
    sw = (np.diff(touch.astype(int), axis=0) != 0).sum(0)
    # contact pairs that involve an actuated link (fingertip/pusher pairs) -> per-joint-group events
    pair_has_act = R.A.sum(0) > 0
    makes = (np.diff(touch.astype(int), axis=0) == 1).sum(0)
    breaks = (np.diff(touch.astype(int), axis=0) == -1).sum(0)
    qa = X[:, R.qa]
    near = (np.minimum(qa - lo, hi - qa) < np.deg2rad(3)) & limited
    near_at_stall = bool(near[max(ts - 5, 0):ts + 6].any())
    in_contact_after = touch[ts:].any(1).mean()
    # rotation-like coordinate: the cost-weighted coordinate with the largest goal error at x0
    wq = np.diag(task.Q)[:nq]
    k = int(np.argmax(wq * np.abs(task.x_goal[:nq] - task.x_0[:nq])))
    prog = (X[:, k] - X[0, k]) / (task.x_goal[k] - X[0, k])
    row = dict(task=name, label=label, seed=seed, true_goal=tg, true_ok=tg < 0.01, stall_step=ts, N=len(us),
               idle_after=len(us) - ts, progress_at_stall=float(prog[ts]), progress_end=float(prog[-1]),
               coord=k, goal_delta=float(task.x_goal[k] - task.x_0[k]),
               makes=[int(v) for v in makes[pair_has_act]], breaks=[int(v) for v in breaks[pair_has_act]],
               n_pairs_touched=int(touch[:, pair_has_act].any(0).sum()),
               near_limit_steps=int(near.any(1).sum()), near_limit_at_stall=near_at_stall,
               near_limit_joints_at_stall=near[max(ts - 5, 0):ts + 6].any(0).astype(int).tolist(),
               contact_frac_after_stall=float(in_contact_after),
               prog_every25=np.round(prog[::25], 2).tolist())
    print(json.dumps(row, default=lambda o: o.item() if hasattr(o, "item") else str(o)), flush=True)
    if out:
      with open(out, 'a') as fo: fo.write(json.dumps(row, default=lambda o: o.item() if hasattr(o, "item") else str(o)) + '\n')
