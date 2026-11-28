"""LPEC-then-re-solve outer loop (deterministic; monotone acceptance on the true-law goal).

Round r, from the incumbent plan (an exact true-law trajectory):
  1. LPEC at the incumbent (lpec.py --quad 1: MILP picks the branches on the biactive set, then the convex
     QP step with those branches fixed, trust radius delta).  No biactive index -> B-stationary -> stop.
  2. Re-solve with LFDDP from the LPEC step, two starts: 'roll' (U*+du with its true rollout) and
     'lifted' (the LPEC's own linearized x, u, cf plan).
  3. Accept the best re-solve if it lowers the incumbent's true goal (keep delta); otherwise shrink delta by
     --shrink and retry from the same incumbent, at most --max-shrinks times in a row.  Stop on success.
usage: lpec_loop.py <Task> <seed> <base_plan.npz> <outdir> [--rounds 6] [--delta 0.05] [--shrink 2.5] [--max-shrinks 2]"""
import sys, os, json, time, shutil, subprocess
import numpy as np

H = '/storage/ice1/5/3/gchou3/mujodico-dev/mujodico_transfer_2026-11-24/mujodico-main-dev/mujodico/docs/handoff_2026-11-22/scripts'
PY = '/storage/ice1/5/3/gchou3/mujodico-dev/mujodico_transfer_2026-11-24/mujodico-main-dev/.venv/bin/python'
ROOT = '/storage/ice1/5/3/gchou3/mujodico-dev/mujodico_transfer_2026-11-24/mujodico-main-dev'
LF = '--mu0 1e-3 --lm 1 --mistrust 1 --dwell 10 --par-ls 1 --ro-every 2 --cycle 2'.split()

name, seed, base, out = sys.argv[1], int(sys.argv[2]), sys.argv[3], sys.argv[4]
args = sys.argv[5:]
opt = lambda k, d, f=float: f(args[args.index(k) + 1]) if k in args else d
rounds, delta = opt('--rounds', 6, int), opt('--delta', 0.05)
shrink, max_shrinks = opt('--shrink', 2.5), opt('--max-shrinks', 2, int)   # trust region: shrink on rejection
os.makedirs(out, exist_ok=True)
env_cpu = dict(os.environ, JAX_PLATFORMS='cpu', GRB_TL='300')
env_gpu = dict(os.environ, XLA_PYTHON_CLIENT_PREALLOCATE='false')


def run(cmd, env, log):
  t0 = time.perf_counter()
  with open(log, 'w') as f:
    rc = subprocess.run(cmd, env=env, cwd=ROOT, stdout=f, stderr=subprocess.STDOUT).returncode
  return rc, time.perf_counter() - t0


def true_goal(plan):
  """True-law goal of a plan's controls (CPU subprocess, to keep this driver free of JAX)."""
  code = (f"import sys,numpy as np; sys.path.insert(0,'{H}'); sys.path.insert(0,'{H}/../../handoff_2026-11-14/followup/scripts');"
          "from mujodico.examples.benchmark_ippas import make_task; from mujodico.examples.methods import IppasLiftedMultipleShooting, util;"
          f"import hard_tasks, extra_tasks; t=make_task('{name}',{seed}); m=IppasLiftedMultipleShooting(t);"
          f"X,_=m.rollout(t.x_0,np.load('{plan}')['us'],0.0); Q=getattr(t,'metric_Q',t.Q);"
          "print('GOAL', float(util.state_cost(Q,t.x_goal,X[-1],t.quaternion_w_idxs)), float(X[:,18].max()))")
  r = subprocess.run([PY, '-c', code], env=env_cpu, cwd=ROOT, capture_output=True, text=True)
  line = [l for l in r.stdout.splitlines() if l.startswith('GOAL')][-1].split()
  return float(line[1]), float(line[2])


T0 = time.perf_counter()
inc = f'{out}/inc_r0_{seed}.npz'
shutil.copy(base, inc)
g_inc, z_inc = true_goal(inc)
rec = dict(task=name, seed=seed, base_goal=g_inc, base_zmax=z_inc, rounds=[], delta=delta)
print(f'seed {seed}: base goal {g_inc:.4f} (pen z max {z_inc:.3f})', flush=True)
reason = 'rounds'
D, n_shrink = delta, 0
for r in range(1, rounds + 1):
  if g_inc < 0.01:
    reason = 'solved'; break
  pre = f'{out}/r{r}'
  rc, t_lpec = run([PY, '-u', f'{H}/lpec.py', name, inc, pre, '--quad', '1', '--deltas', str(D)], env_cpu, f'{pre}_lpec.log')
  try:
    summ = json.load(open(f'{pre}_summary.json'))
  except Exception:
    reason = f'lpec failed (rc {rc})'; break
  info = dict(round=r, delta=D, nbi=summ['nbi'], t_lpec=t_lpec)
  if summ['nbi'] == 0:
    rec['rounds'].append(info); reason = 'B-stationary (no biactive index)'; break
  if not summ['results']:
    rec['rounds'].append(info)
    if n_shrink >= max_shrinks:
      reason = 'lpec: no step'; break
    D, n_shrink = D / shrink, n_shrink + 1
    continue
  res = summ['results'][0]
  info.update(pressed=len(res['pressed']), pred=res['pred'], step_goal=res['goal_true'])
  cands = []
  for mode, f in (('roll', f'{pre}_D{D}_roll.npz'), ('lifted', f'{pre}_D{D}.npz')):
    lab = f'LP{r}{mode}'
    sd = f'{out}/plans'
    rc, t_re = run([PY, f'{H}/lfddp.py', name, f'{seed}:{seed + 1}', lab, f'{out}/resolve.jsonl'] + LF + ['--init-plan', f],
                   dict(env_gpu, SAVE_DIR=sd), f'{pre}_{mode}.log')
    p = f'{sd}/{lab}_{name}_{seed}.npz'
    if rc == 0 and os.path.exists(p):
      g, z = true_goal(p)
      cands.append((g, z, mode, p, t_re))
      info[f'goal_{mode}'] = g; info[f'zmax_{mode}'] = z; info[f't_{mode}'] = t_re
  if not cands:
    rec['rounds'].append(info); reason = 'resolve failed'; break
  g, z, mode, p, _ = min(cands)
  info['accepted'] = bool(g < g_inc - 1e-4)
  rec['rounds'].append(info)
  print(f'  round {r} (delta {D:.3g}): {summ["nbi"]} biactive, pressed {info["pressed"]}, step alone {info["step_goal"]:.3f}; '
        f're-solve roll {info.get("goal_roll", float("nan")):.4f} lifted {info.get("goal_lifted", float("nan")):.4f} '
        f'-> {"accept " + mode if info["accepted"] else "reject"}', flush=True)
  if not info['accepted']:
    if n_shrink >= max_shrinks:
      reason = 'no improvement'; break
    D, n_shrink = D / shrink, n_shrink + 1      # trust region: retry from the same incumbent with a smaller step
    continue
  n_shrink = 0
  inc = f'{out}/inc_r{r}_{seed}.npz'
  shutil.copy(p, inc)
  g_inc, z_inc = g, z
else:
  reason = 'solved' if g_inc < 0.01 else 'rounds'
rec.update(final_goal=g_inc, final_zmax=z_inc, ok=g_inc < 0.01, reason=reason, wall=time.perf_counter() - T0, final_plan=inc)
print(f'seed {seed}: final goal {g_inc:.4f} (pen z max {z_inc:.3f}), {reason}, wall {rec["wall"]:.0f} s', flush=True)
with open(f'{out}/loop.jsonl', 'a') as f:
  f.write(json.dumps(rec) + '\n')
