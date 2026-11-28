"""E1: is a relocation worth anything at a stalled plan?
  E1a: G = dJ/dr at r = 0 (controls fixed) through the smoothed law, multipliers 1 and 0.1.
  E1b: relaxed solve with free jumps (rho = 0, cap c = 10), 100 iterations from the stalled plan.
usage: e1_reloc.py <Task> <plan_dir> <label> <out.jsonl> [seeds a:b] [--no-b] [--iters 100]"""
import os, sys, json, glob, time
import numpy as np, jax, jax.numpy as jp
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, '/storage/ice1/5/3/gchou3/mujodico-dev/mujodico_transfer_2026-11-24/mujodico-main-dev/mujodico/docs/handoff_2026-11-14/followup/scripts')
from mujodico import mjx
from mujodico.examples.benchmark_ippas import make_task
from mujodico.examples.methods import util
import hard_tasks  # noqa
from reloc_lms import RelocLMS
from e0b_stall import stall_step

name, pdir, label, out = sys.argv[1:5]
args = sys.argv[5:]
seeds = None
if args and ':' in args[0]:
  a, b = (int(v) for v in args[0].split(':')); seeds = set(range(a, b))
do_b = '--no-b' not in args
iters = int(args[args.index('--iters') + 1]) if '--iters' in args else 100
reg = float(args[args.index('--reg') + 1]) if '--reg' in args else 1e-4
kw = json.loads(args[args.index('--kw') + 1]) if '--kw' in args else {}
rho_b = float(args[args.index('--rho') + 1]) if '--rho' in args else 0.0
files = sorted(glob.glob(f'{pdir}/{label}_{name}_*.npz'), key=lambda f: int(f.rsplit('_', 1)[1][:-4]))
R = None
for f in files:
  seed = int(f.rsplit('_', 1)[1][:-4])
  if seeds is not None and seed not in seeds:
    continue
  task = make_task(name, seed)
  if R is None:
    R = RelocLMS(task, verbose=True, reg=reg, **kw)
    m = task.model; nq = m.nq
    mo = mjx.put_model(m, impl='jax', contact_approximation=task.contact_approx, contact_smoothing=1e-3)
    d0 = mjx.make_data(mo, impl=mo.impl)
    dist_fn = jax.jit(jax.vmap(lambda x: mjx.fwd_position(mo, d0.replace(qpos=x[:nq]))._impl.contact.dist))
  else:
    R.update(task)
  z = np.load(f); us = z['us']
  sc = lambda x: float(util.state_cost(task.Q, task.x_goal, x, task.quaternion_w_idxs))
  X, _ = R.roll(task.x_0, us, None, 0.0, full=True)
  c = np.array([sc(x) for x in X]); tg = c[-1]; ts = stall_step(c)
  row = dict(task=name, label=label, seed=seed, true_goal=tg, true_ok=bool(tg < 0.01), stall_step=ts)
  vh = R.vmax * R.dt
  qa = X[:, R.qa]
  stroke = np.sign(qa[ts] - qa[max(ts - 25, 0)])
  for sm in (1.0, 0.1):
    G = R.grad_r(task.x_0, us, None, sm)
    S = np.abs(G) * vh
    t_, j_ = np.unravel_index(np.argmax(S), S.shape)
    row[f'V_{sm}'] = float(S.max())
    row[f'argmax_t_{sm}'] = int(t_); row[f'argmax_j_{sm}'] = int(j_)
    row[f'after_stall_{sm}'] = bool(t_ >= ts)
    row[f'against_stroke_{sm}'] = bool(np.sign(-G[t_, j_]) == -stroke[j_]) if stroke[j_] != 0 else None
    # share of |G| mass after the stall
    row[f'mass_after_stall_{sm}'] = float(S[ts:].sum() / max(S.sum(), 1e-30))
    row[f'J_{sm}'] = R.J(task.x_0, us, None, sm)
  if do_b and not row['true_ok']:
    st = R.init_from_plan(X, us)
    hist = []
    tic = time.perf_counter()
    h = R.phase(st, 'E1b', rho=rho_b, f_ref=R.f_ref_of(st['w']), smoothing=1.0, iters=iters, mu_init=1e-3, mu_min=1e-4, hist=hist)
    x, w = st['x'], st['w']
    # tunnel check: min signed distance along the jump-inclusive full-law rollout
    Xj, _ = R.roll(x[0], w[:, :R.nu], w[:, R.nu + R.ncf:], 1.0, full=True)
    dist = np.asarray(dist_fn(jp.asarray(Xj)))
    row.update({('b_' + k): v for k, v in h.items() if k not in ('tag',)})
    row['b_min_gap'] = float(dist.min()) if np.isfinite(dist).all() else None
    row['b_reached'] = bool(h['goal'] < 0.005)
    row['b_time'] = time.perf_counter() - tic
    if os.environ.get('SAVE_DIR'):
      os.makedirs(os.environ['SAVE_DIR'], exist_ok=True)
      np.savez(f"{os.environ['SAVE_DIR']}/{os.environ.get('TAG', 'e1b')}_{name}_{seed}.npz", xs=x, w=w, us=w[:, :R.nu], rs=w[:, R.nu + R.ncf:])
  print(json.dumps({k: (round(v, 5) if isinstance(v, float) else v) for k, v in row.items()}, default=lambda o: o.item() if hasattr(o, "item") else str(o)), flush=True)
  with open(out, 'a') as fo:
    fo.write(json.dumps(row, default=lambda o: o.item() if hasattr(o, "item") else str(o)) + '\n')
