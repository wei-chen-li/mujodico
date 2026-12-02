"""Step-doubling local-error test (2026-11-30, user request).

For a stored plan (controls us, task at dt): roll out the coarse true law X.  At EVERY visited state X[k] with the plan's command
u_k compare one coarse step  x_c = F_dt(X[k], u_k)  with two half steps of the refined model  x_f = F_dt/2(F_dt/2(X[k], u_k), u_k)
(the refined model = robust_table.fine(cls, 2): dt/2, REFSAFE contact time constant follows dt, exactly what the dt/2 replays use).
The difference is a per-step a-posteriori estimate of the discretisation (model) error -- like step doubling in adaptive ODE solvers.

Per step k (free bodies = freejoint objects / tools; worst body):
  ep_k  pose error   |dp| + L |dtheta|        (mm; L = 50 mm lever)
  ev_k  velocity err |dv| + L |dw|            (m/s)
  er_k  robot error  max |dq_joint|           (rad) and max |dqd_joint| (rad/s)
Per plan: max / median / sum over k, argmax step, plus labels from the dt/2 open-loop replay (robust_table.held_fine with POS_ONLY=1 =
pose-robust, OBJ_ONLY=1 = rest-robust) and the coarse metric.

usage: step_doubling.py OUT.jsonl RESDIR:LABEL[:TASKOVERRIDE] ...   (rows with true_goal < MAXM (0.05) + explicit EXTRA=lab:task:seed:taskmodel)
"""
import os, sys, json
D = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..')
for p in ('handoff_2026-11-23_bench/scripts', 'handoff_2026-11-25_mech/scripts', 'handoff_2026-11-27_diag/scripts',
          'handoff_2026-11-28_fixes/scripts', 'handoff_2026-11-29_tools/scripts', 'handoff_2026-11-30_allegro/scripts'):
  sys.path.insert(0, os.path.join(D, p))
import numpy as np
import jax, jax.numpy as jp
jax.config.update('jax_enable_x64', True)
import bench_tasks as T, mech_tasks, diag_tasks, fix_tasks, tool_tasks
from simtools import sim_true, metric
from mujodico.examples.methods import IppasLiftedMultipleShooting
_argv = sys.argv; sys.argv = [_argv[0]]
import robust_table as RT          # (its main loop iterates over sys.argv[1:])
sys.argv = _argv

OUT = sys.argv[1]
MAXM = float(os.environ.get('MAXM', '0.05'))
L = 0.05
cpu = jax.devices('cpu')[0]
_STEP = {}


def steppers(task_name, seed):
  key = task_name
  if key not in _STEP:
    t = T.TASKS[task_name](seed)
    # PIN_TC=1: pure TIME refinement -- the refined stepper keeps the coarse model's contact time constant (2 dt_coarse; REFSAFE
    # otherwise clamps it to 2 dt_fine = ~4x stiffer contact).  The dt/2 replay LABELS are unaffected (built without FIX_TC).
    if os.environ.get('PIN_TC') == '1':
      os.environ['FIX_TC'] = str(2 * float(t.model.opt.timestep))
    tf = RT.fine(T.TASKS[task_name], 2)(seed)
    os.environ.pop('FIX_TC', None)
    with jax.default_device(cpu):
      cm = IppasLiftedMultipleShooting(t); cm.rollout(t.x_0, np.zeros((t.horizon, t.nu)), 0.0)
      fm = IppasLiftedMultipleShooting(tf); fm.rollout(tf.x_0, np.zeros((tf.horizon, tf.nu)), 0.0)
      cs = cm.transcription.true_step; fs = fm.transcription.true_step
      fc = jax.jit(lambda x, u: cs(x, u, jp.asarray(0.0))[0])
      ff = jax.jit(lambda x, u: fs(fs(x, u, jp.asarray(0.0))[0], u, jp.asarray(0.0))[0])
    _STEP[key] = (fc, ff)
  return _STEP[key]


def quat_angle(q1, q2):
  d = abs(float(np.dot(q1, q2)) / (np.linalg.norm(q1) * np.linalg.norm(q2) + 1e-12))
  return 2 * np.arccos(min(1.0, d))


def analyse(lab, task_name, seed, us, coarse_metric):
  t = T.TASKS[task_name](seed); m = t.model
  fc, ff = steppers(task_name, seed)
  with jax.default_device(cpu):
    X = np.asarray(sim_true(t, us))
    free = [j for j in range(m.njnt) if int(m.jnt_type[j]) == 0]
    act = [int(m.actuator_trnid[a, 0]) for a in range(m.nu)]
    act = [j for j in act if int(m.jnt_type[j]) in (2, 3)]
    qa = np.array([int(m.jnt_qposadr[j]) for j in act]); va = np.array([m.nq + int(m.jnt_dofadr[j]) for j in act])
    ep, ev, eq, eqd, sanity = [], [], [], [], []
    for k in range(len(us)):
      x = jp.asarray(X[k]); u = jp.asarray(us[k])
      xc = np.asarray(fc(x, u)); xf = np.asarray(ff(x, u))
      sanity.append(float(np.max(np.abs(xc - X[k + 1]))))
      if not (np.all(np.isfinite(xc)) and np.all(np.isfinite(xf))):
        ep.append(np.inf); ev.append(np.inf); eq.append(np.inf); eqd.append(np.inf); continue
      p_, v_ = 0.0, 0.0
      for j in free:
        a = int(m.jnt_qposadr[j]); b = m.nq + int(m.jnt_dofadr[j])
        p_ = max(p_, 1e3 * (np.linalg.norm(xc[a:a + 3] - xf[a:a + 3]) + L * quat_angle(xc[a + 3:a + 7], xf[a + 3:a + 7])))
        v_ = max(v_, np.linalg.norm(xc[b:b + 3] - xf[b:b + 3]) + L * np.linalg.norm(xc[b + 3:b + 6] - xf[b + 3:b + 6]))
      ep.append(p_); ev.append(v_)
      eq.append(float(np.max(np.abs(xc[qa] - xf[qa]))) if len(qa) else 0.0)
      eqd.append(float(np.max(np.abs(xc[va] - xf[va]))) if len(va) else 0.0)
    # labels: dt/2 open-loop replay (same as robust_table)
    tf = RT.fine(T.TASKS[task_name], 2)(seed)
    Xf = np.asarray(sim_true(tf, np.repeat(us, 2, 0)))[::2]
  os.environ['POS_ONLY'] = '1'; os.environ.pop('OBJ_ONLY', None); pose = RT.held_fine(tf, Xf)
  os.environ.pop('POS_ONLY'); os.environ['OBJ_ONLY'] = '1'; rest = RT.held_fine(tf, Xf); os.environ.pop('OBJ_ONLY')
  ep, ev, eq, eqd = (np.array(a) for a in (ep, ev, eq, eqd))
  # last 20% of the plan (the hold phase) separately
  tail = slice(int(0.8 * len(us)), None)
  row = dict(label=lab, task=task_name, seed=seed, N=len(us), coarse=coarse_metric, pose_fine=float(pose), rest_fine=float(rest),
             sanity=float(max(sanity)),
             ep_max=float(ep.max()), ep_med=float(np.median(ep)), ep_sum=float(np.sum(ep)), ep_arg=int(ep.argmax()), ep_tail_max=float(ep[tail].max()),
             ev_max=float(ev.max()), ev_med=float(np.median(ev)), ev_sum=float(np.sum(ev)), ev_arg=int(ev.argmax()), ev_tail_max=float(ev[tail].max()),
             eq_max=float(eq.max()), eq_med=float(np.median(eq)), eqd_max=float(eqd.max()), eqd_med=float(np.median(eqd)),
             eqd_tail_max=float(eqd[tail].max()),
             ep_series=[round(float(v), 4) for v in ep], ev_series=[round(float(v), 5) for v in ev])
  return row


done = set()
if os.path.exists(OUT):
  for l in open(OUT):
    r = json.loads(l); done.add((r['label'], r['task'], r['seed']))
jobs = []
for spec in sys.argv[2:]:
  parts = spec.split(':'); R_, lab = parts[0], parts[1]; over = parts[2] if len(parts) > 2 else None
  for l in open(os.path.join(R_, 'g.jsonl')):
    r = json.loads(l)
    if r['label'] != lab or r['true_goal'] >= MAXM:
      continue
    f = os.path.join(R_, 'plans', f"{lab}_{r['task']}_{r['seed']}.npz")
    if os.path.exists(f):
      jobs.append((lab, over or r['task'], r['seed'], f, r['true_goal']))
for e in filter(None, os.environ.get('EXTRA', '').split(',')):   # lab:task:seed:taskmodel:resdir (plans with metric >= MAXM, e.g. exploits)
  lab, tk, s, tm, R_ = e.split(':')
  jobs.append((lab, tm, int(s), os.path.join(R_, 'plans', f'{lab}_{tk}_{s}.npz'), float('nan')))
jobs.sort(key=lambda j: j[1])
for lab, tk, s, f, c in jobs:
  if (lab, tk, s) in done:
    continue
  us = np.load(f)['us']
  try:
    row = analyse(lab, tk, s, us, c)
  except Exception as ex:
    print('FAIL', lab, tk, s, repr(ex)[:200], flush=True); continue
  with open(OUT, 'a') as fo:
    fo.write(json.dumps(row) + '\n')
  print(f"{lab:9s} {tk:28s} s{s:<3d} coarse {c:.4f} pose@dt/2 {row['pose_fine']:.4f} rest@dt/2 {row['rest_fine']:.4f} | "
        f"ep max {row['ep_max']:7.2f} mm (k{row['ep_arg']}) med {row['ep_med']:.3f} | ev max {row['ev_max']:.3f} m/s med {row['ev_med']:.4f} | "
        f"eqd max {row['eqd_max']:.2f} | sanity {row['sanity']:.1e}", flush=True)
