"""Does the cost signal reach the tool / the target?  (2026-11-30, test 2 of the framework plan)

For a task (planning model = <task>Heavy100, as tool_fast.sh plans first) and a control sequence U (zeros = the search's start, or a
stored stalled plan), compute forward-mode directional derivatives of the SMOOTHED rollout (IppasLiftedMultipleShooting._rollout, the
contact law the planner uses, smoothing = contact_smoothing x MULT) along every actuator x 3 time blocks (first / middle / last third,
unit command change).  Per joint group (robot, each unactuated joint) report:
  J      the group's share of the cost  sum_t x_t'Q x_t (+ Qf at the end)  (Q, Qf masked to the group's qpos/qvel rows)
  |dJ|   max over directions of |dJ_group / d direction|  (absolute)
  |dq|   max over directions and time of |d qpos_group(t) / d direction|   (does the object move at all, first order)
usage: grad_reach.py OUT.jsonl SPEC ...   SPEC = task:seed[:plan.npz]   (MULTS env, default 160,10,1,0)"""
import os, sys, json
D = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..')
for p in ('handoff_2026-11-23_bench/scripts', 'handoff_2026-11-25_mech/scripts', 'handoff_2026-11-27_diag/scripts',
          'handoff_2026-11-28_fixes/scripts', 'handoff_2026-11-29_tools/scripts', 'handoff_2026-11-30_allegro/scripts'):
  sys.path.insert(0, os.path.join(D, p))
import numpy as np
import jax, jax.numpy as jp
jax.config.update('jax_enable_x64', True)
import bench_tasks as T, mech_tasks, diag_tasks, fix_tasks, tool_tasks
from mujodico.examples.methods import IppasLiftedMultipleShooting, util

OUT = sys.argv[1]
MULTS = [float(v) for v in os.environ.get('MULTS', '160,10,1,0').split(',')]
cpu = jax.devices('cpu')[0]


def groups(m, nu):
  act = sorted({int(m.actuator_trnid[a, 0]) for a in range(m.nu)})
  G = {'robot': ([], [])}
  for j in range(m.njnt):
    qa, va = int(m.jnt_qposadr[j]), m.nq + int(m.jnt_dofadr[j])
    nq_, nv_ = {0: (7, 6), 1: (4, 3), 2: (1, 1), 3: (1, 1)}[int(m.jnt_type[j])]
    q = list(range(qa, qa + nq_)); v = list(range(va, va + nv_))
    if j in act:
      G['robot'][0].extend(q); G['robot'][1].extend(v)
    elif m.joint(j).name != 'clock':
      G[m.joint(j).name] = (q, v)
  return G


for spec in sys.argv[2:]:
  parts = spec.split(':'); task, seed = parts[0], int(parts[1]); plan = parts[2] if len(parts) > 2 else None
  pname = task + 'Heavy100' if task + 'Heavy100' in T.TASKS else task
  t = T.TASKS[pname](seed); m = t.model; N, nu = t.horizon, t.nu
  U0 = np.zeros((N, nu)) if plan is None else np.load(plan)['us']
  G = groups(m, nu); nx = t.nx
  Q = np.asarray(t.Q); Qf = np.asarray(getattr(t, 'Qf', t.Q)); goal = jp.asarray(t.x_goal); qw = t.quaternion_w_idxs
  masks = {}
  for g, (q, v) in G.items():
    mk = np.zeros(nx); mk[q + v] = 1.0; masks[g] = mk
  names = list(G)
  QG = jp.asarray(np.stack([Q * np.outer(masks[g], masks[g]) for g in names]))
  QfG = jp.asarray(np.stack([Qf * np.outer(masks[g], masks[g]) for g in names]))
  with jax.default_device(cpu):
    tm = IppasLiftedMultipleShooting(t); tm.rollout(t.x_0, U0, 0.0)
    roll = tm._rollout; cs = tm.transcription.contact_smoothing; x0 = jp.asarray(t.x_0)

    def costs(xs):
      st = jax.vmap(lambda Qg: jp.sum(jax.vmap(lambda x: util.state_cost(Qg, goal, x, qw))(xs[:-1])))(QG)
      te = jax.vmap(lambda Qg: util.state_cost(Qg, goal, xs[-1], qw))(QfG)
      return st + te

    # directions: actuator a, block b (thirds of the horizon), unit command change
    V = []
    for a in range(nu):
      for b in range(3):
        v = np.zeros((N, nu)); v[b * N // 3:(b + 1) * N // 3, a] = 1.0; V.append(v)
    V = jp.asarray(np.array(V))
    for mult in MULTS:
      eps = jp.asarray(cs * mult)
      f = lambda us: (lambda xs: (xs, costs(xs)))(roll(x0, us, eps)[0])
      (xs, J), _ = jax.jvp(f, (jp.asarray(U0),), (V[0],))
      jv = jax.jit(jax.vmap(lambda v: jax.jvp(f, (jp.asarray(U0),), (v,))[1]))
      dxs, dJ = jv(V)
      dxs = np.asarray(dxs); dJ = np.asarray(dJ); J = np.asarray(J); xs = np.asarray(xs)
      row = dict(task=task, plan_model=pname, seed=seed, plan=plan, mult=mult, J_total=float(J.sum()))
      for i, g in enumerate(names):
        q = G[g][0]
        dq = float(np.nanmax(np.abs(dxs[:, :, q]))) if q else 0.0
        row[g] = dict(J=float(J[i]), dJ=float(np.nanmax(np.abs(dJ[:, i]))), dq=dq)
      with open(OUT, 'a') as fo:
        fo.write(json.dumps(row) + '\n')
      print(f"{task:26s} s{seed} {'zero' if plan is None else os.path.basename(plan)[:22]:22s} smoothing x{mult:<5g} J {J.sum():8.3f} | " +
            ' '.join(f"{g}: J {row[g]['J']:.3g} dJ {row[g]['dJ']:.2g} dq {row[g]['dq']:.2g}" for g in names), flush=True)
