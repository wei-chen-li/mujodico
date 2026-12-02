"""GCS-SDP (Graesdal et al., "Towards Tight Convex Relaxations for Contact-Rich Manipulation", RSS 2024).

Official implementation: github.com/bernhardpg/planning-through-contact, branch rss24-towards-tight-convex
(commit 505ddee4871e86d40045f0891fa0686154984f58), cloned to /storage/ice1/5/3/gchou3/ext_baselines/planning-through-contact
and run unchanged in its own venv (ext_baselines/venvs/ptc, drake 1.40.0 + MOSEK) through ../gcs_sdp_worker.py.

Pipeline per seed:
  1. Task instance -> planner problem: slider geometry = ours (PushBox2d box 0.30 x 0.16; PushT2dHard T = their TPusher2d
     scaled x1.2, which is exactly our T, frame origin = our hinge), pusher radius 0.03, slider start = x0[2:5],
     goal = x_goal[2:5], pusher start = x0[0:2], pusher goal = pusher start (paper protocol: pusher returns).
     Repo default plan config (create_plans.py) otherwise: 3 knots / contact mode (4 s), 3 knots / non-collision mode
     (2 s), default costs, rounding_steps 100, MOSEK tol 1e-4 (relaxation), SNOPT rounding tol 1e-5.
  2. Worker: relaxed GCS SDP (MOSEK) -> SamplePaths + SolveConvexRestriction (100 sampled paths) -> SNOPT nonlinear
     rounding from the first row of each restriction -> best rounded path (PlanarPushingPlanner.plan_path).
  3. Transfer (xfer_pusht.py machinery): the rounded plan (body-frame pusher point + slider pose, sampled every 0.01 s of
     plan time) is retimed to our horizon (see _retime) and tracked under the TRUE law with xfer_pusht's body-frame
     deadbeat tracker (u = (planned body point on the predicted simulated slider - pusher)/dt + F_ff/kv, clipped to
     +-0.5); the tracker's commands are returned as open-loop us (so the judge's dt rollout reproduces the tracking).

opts:
  c          'matched' (default: limit-surface ratio from our viscous slider damping, tau_max/f_max = sqrt(0.4/20)) or a
             number (paper/repo: 0.3)
  mu_p       pusher-slider friction (default 0.05 = paper; ours is 0 (condim 1) but mu_p = 0 turns the friction cone
             into an equality the SDP relaxation code rejects; repo default_plan_config uses 0.1)
  mu_table   0.5, mass 0.1 (repo; only scale the force units in the quasi-static model, see NOTES)
  v_free     0.4 m/s pusher speed used to retime non-contact segments
  settle     0.3 s left at the end of the horizon after the last contact mode
  ff         'vel' (default: feedforward force = slider damping 20 * planned slider velocity) or 'none'
  timeout_s  1500 (worker wall-clock limit)
  frame      'body' (default, xfer_pusht default: deadbeat on the planned body point of the simulated slider) or 'world'
             (track the planned world pusher path with gain K = 10 + feedforward)
  cache_dir  optional: cache worker outputs keyed by the planner input (diagnostics only; node-local)
  rounding_steps, num_knot_points_contact, num_knot_points_non_collision, time_in_contact, time_non_collision
"""
import json
import os
import subprocess
import sys
import tempfile
import time

import numpy as np

_HERE = os.path.dirname(os.path.abspath(__file__))
_SCRIPTS = os.path.dirname(_HERE)
_BL = os.path.dirname(_SCRIPTS)
_POP = os.path.join(os.path.dirname(_BL), 'handoff_2026-12-01_pop', 'scripts')
EXT = '/storage/ice1/5/3/gchou3/ext_baselines'
REPO = os.path.join(EXT, 'planning-through-contact')
PY = os.path.join(EXT, 'venvs', 'ptc', 'bin', 'python')
WORKER = os.path.join(_SCRIPTS, 'gcs_sdp_worker.py')

D_LIN, D_ROT = 20.0, 0.4          # slide / hinge damping of the slider (both tasks)
KV, UMAX = 10.0, 0.5


def _xfer():
  if _POP not in sys.path:
    sys.path.insert(0, _POP)
  import xfer_pusht
  return xfer_pusht


def _geometry(task_name):
  if task_name.startswith('PushBox2d'):
    return dict(slider='box', box_w=0.30, box_h=0.16, max_r=float(np.hypot(0.15, 0.16)))
  if task_name.startswith('PushT2d'):
    # ours: bar 0.24 x 0.06 centred at y=+0.06, stem 0.06 x 0.18 centred at y=-0.06 (body origin = hinge)
    # = TPusher2d default (bar 0.2 x 0.05, stem 0.05 x 0.15) x 1.2; origin 0.06 below the bar centre.
    return dict(slider='tee', tee_scale=1.2, tee_com_offset_y=-0.06, max_r=float(np.hypot(0.12, 0.24)))
  raise ValueError(f'gcs_sdp: no planar-pushing model for {task_name}')


def _retime(seg_t0, seg_t1, seg_mode, seg_len, T_avail, v_free):
  """Map plan time -> our time.  Non-contact segments before the last contact mode take max(L / v_free, 0.05) s
  (L = pusher path length); contact segments share the rest of T_avail in proportion to their plan durations;
  trailing non-contact segments (the pusher's return to its start pose) run at v_free after that and are cut by the
  horizon.  Falls back to a uniform scaling of the pre-return plan into T_avail if contact time would be < 0.5 s."""
  n = len(seg_t0)
  contact = [m != 0 for m in seg_mode]
  last_c = max([i for i in range(n) if contact[i]], default=-1)
  dur_plan = np.asarray(seg_t1) - np.asarray(seg_t0)
  dur = np.zeros(n)
  for i in range(n):
    if not contact[i]:
      dur[i] = max(seg_len[i] / v_free, 0.05)
  free_pre = dur[:last_c + 1].sum()
  c_plan = sum(dur_plan[i] for i in range(n) if contact[i])
  how = 'free@v_free+contact_proportional'
  if last_c < 0 or T_avail - free_pre < 0.5:
    s = T_avail / max(dur_plan[:last_c + 1].sum(), 1e-9)
    for i in range(last_c + 1):
      dur[i] = dur_plan[i] * s
    how = 'uniform'
  else:
    for i in range(n):
      if contact[i]:
        dur[i] = dur_plan[i] * (T_avail - free_pre) / c_plan
  new_t0 = np.concatenate(([0.0], np.cumsum(dur)[:-1]))
  return new_t0, new_t0 + dur, how, float(np.sum(dur[:last_c + 1]))


class _GCS:
  def __init__(self, task_name, opts):
    self.name = task_name
    self.opts = dict(opts)
    self.law = None

  def _plan(self, cfg):
    cache = self.opts.get('cache_dir')
    if cache:
      import hashlib
      fc = os.path.join(cache, hashlib.sha1(json.dumps(cfg, sort_keys=True).encode()).hexdigest()[:16] + '.npz')
      if os.path.exists(fc):
        z = dict(np.load(fc)); info = json.loads(str(z.pop('info'))); info['cached'] = True
        return z, info
      z, info = self._plan_run(cfg)
      if z is not None:
        os.makedirs(cache, exist_ok=True)
        np.savez(fc, info=json.dumps(info), **z)
      return z, info
    return self._plan_run(cfg)

  def _plan_run(self, cfg):
    with tempfile.TemporaryDirectory(prefix='gcs_sdp_') as d:
      fi, fo = os.path.join(d, 'in.json'), os.path.join(d, 'out.npz')
      json.dump(cfg, open(fi, 'w'))
      env = dict(os.environ)
      env['PYTHONPATH'] = REPO
      env.setdefault('MOSEKLM_LICENSE_FILE', os.path.expanduser('~/mosek/mosek.lic'))
      env['MPLBACKEND'] = 'Agg'
      for k in ('JAX_PLATFORMS', 'XLA_FLAGS'):
        env.pop(k, None)
      t0 = time.perf_counter()
      try:
        p = subprocess.run([PY, '-W', 'ignore', WORKER, fi, fo], env=env, capture_output=True, text=True,
                           timeout=float(self.opts.get('timeout_s', 1500)), cwd=d)
      except subprocess.TimeoutExpired:
        return None, dict(error='worker timeout', worker_s=time.perf_counter() - t0)
      wall = time.perf_counter() - t0
      if not os.path.exists(fo):
        return None, dict(error=f'worker failed (exit {p.returncode})', worker_s=wall, stderr=p.stderr[-1500:],
                          stdout=p.stdout[-500:])
      z = dict(np.load(fo))
    info = json.loads(str(z.pop('info')))
    info['worker_s'] = wall
    return z, info

  def solve(self, task, seed):
    o = self.opts
    g = _geometry(self.name)
    x0 = np.asarray(task.x_0, float)
    xg = np.asarray(task.x_goal, float)
    c = o.get('c', 'matched')
    c_val = float(np.sqrt(D_ROT / D_LIN) / g['max_r']) if c == 'matched' else float(c)
    cfg = {k: v for k, v in g.items() if k != 'max_r'}
    cfg.update(pusher_radius=float(task.model.geom_size[0][0]), mu_p=float(o.get('mu_p', 0.05)),
               mu_table=float(o.get('mu_table', 0.5)), mass=float(o.get('mass', 0.1)), c=c_val,
               slider_start=x0[2:5].tolist(), slider_goal=xg[2:5].tolist(), pusher_start=x0[0:2].tolist(),
               pusher_goal=x0[0:2].tolist(), rounding_steps=int(o.get('rounding_steps', 100)),
               max_mosek_solve_time=float(o.get('max_mosek_solve_time', 300.0)), sample_dt=0.01)
    for k in ('num_knot_points_contact', 'num_knot_points_non_collision', 'time_in_contact', 'time_non_collision'):
      if k in o:
        cfg[k] = o[k]
    z, info = self._plan(cfg)
    H = int(task.horizon)
    dt = float(task.model.opt.timestep)
    info['c_used'] = c_val
    if z is None or 't' not in z:
      info.setdefault('error', 'no rounded plan')
      return dict(us=np.zeros((H, 2)), info=info)

    # ---- retime ----
    X = _xfer()
    t, mode = z['t'], z['mode']
    seg_t0, seg_t1, seg_mode = z['seg_t0'], z['seg_t1'], z['seg_mode']
    seg_len = []
    for a, b in zip(seg_t0, seg_t1):
      m = (t >= a - 1e-9) & (t <= b + 1e-9)
      P = z['p_WP'][m]
      seg_len.append(float(np.sum(np.linalg.norm(np.diff(P, axis=0), axis=1))) if len(P) > 1 else 0.0)
    T_avail = H * dt - float(o.get('settle', 0.3))
    nt0, nt1, how, T_used = _retime(seg_t0, seg_t1, seg_mode, seg_len, T_avail, float(o.get('v_free', 0.4)))
    info.update(retime=how, plan_T=float(seg_t1[-1]), plan_T_pre_return=float(seg_t1[max(
        [i for i in range(len(seg_mode)) if seg_mode[i] != 0], default=len(seg_mode) - 1)]), our_T_used=T_used,
        T_avail=T_avail, n_contact_modes=int(sum(1 for m in seg_mode if m != 0)))

    th = np.unwrap(z['theta'])
    th += np.round((x0[4] - th[0]) / (2 * np.pi)) * 2 * np.pi
    segs = []
    vmax = 0.0
    for i in range(len(t) - 1):
      if t[i + 1] - t[i] < 1e-9:
        continue
      k = int(np.searchsorted(seg_t1, 0.5 * (t[i] + t[i + 1])))
      k = min(k, len(seg_t0) - 1)
      sc = (nt1[k] - nt0[k]) / max(seg_t1[k] - seg_t0[k], 1e-12)
      a, b = nt0[k] + (t[i] - seg_t0[k]) * sc, nt0[k] + (t[i + 1] - seg_t0[k]) * sc
      pose0 = (z['p_WB'][i, 0], z['p_WB'][i, 1], th[i])
      pose1 = (z['p_WB'][i + 1, 0], z['p_WB'][i + 1, 1], th[i + 1])
      Fb = np.zeros(2)
      if seg_mode[k] != 0 and o.get('ff', 'vel') == 'vel' and b - a > 1e-12:
        v_w = (z['p_WB'][i + 1] - z['p_WB'][i]) / (b - a)
        Fb = X._rot(-th[i], D_LIN * v_w)          # body-frame force (the tracker rotates it by the simulated yaw)
      vmax = max(vmax, float(np.linalg.norm(z['p_WP'][i + 1] - z['p_WP'][i]) / max(b - a, 1e-12)))
      segs.append((a, b, pose0, pose1, [z['p_BP'][i].copy(), z['p_BP'][i + 1].copy()], Fb))
    info['max_planned_pusher_speed'] = vmax

    # ---- track under the true law ----
    t0 = time.perf_counter()
    if self.law is None:
      self.law = X.TrueLaw(task)
    X.DTS = dt
    us, xs, err = X.track(self.law, task, segs, K=float(o.get('K', 10.0)), H=H, frame=o.get('frame', 'body'))
    info['transfer_s'] = time.perf_counter() - t0
    self.last = dict(xs=xs, err=err, z=z, segs=segs, nt0=nt0, nt1=nt1)      # diagnostics
    info['track_rms'] = float(np.sqrt(np.nanmean(err ** 2))) if np.isfinite(err).any() else None
    info['track_max'] = float(np.nanmax(err)) if np.isfinite(err).any() else None
    Q = np.asarray(getattr(task, 'metric_Q', task.Q))
    e = xs[-1] - xg
    info['track_goal'] = float(e @ Q @ e)
    plan_end = np.array([z['p_WB'][-1, 0], z['p_WB'][-1, 1], th[-1]])
    info['plan_end_pose'] = plan_end.tolist()
    return dict(us=us, info=info)


def make(task_name, opts):
  return _GCS(task_name, opts)
