"""Solve and inspect the existing IpoptLiftedMultipleShooting PushBox2d case."""
import argparse
import json
from pathlib import Path

import jax
import mujoco
import numpy as np

from mujodico.examples.methods.ipopt_lifted_multiple_shooting import IpoptLiftedMultipleShooting
from mujodico.examples.tasks.push_box_2d import PushBox2d


def signed_gaps(task, xs):
  """Measure geometry directly, independently of the constitutive contact law."""
  model = task.model
  data = mujoco.MjData(model)
  pusher = model.geom('pusher_geom').id
  box = model.geom('object_geom').id
  gaps = []
  for x in xs:
    data.qpos[:] = x[:model.nq]
    mujoco.mj_kinematics(model, data)
    gaps.append(mujoco.mj_geomDistance(model, data, pusher, box, 10., None))
  return np.asarray(gaps)


def save_visuals(task, trajectory, gaps, directory):
  import matplotlib
  matplotlib.use('Agg')
  import matplotlib.pyplot as plt
  from matplotlib.animation import FuncAnimation, PillowWriter
  from matplotlib.patches import Circle, Polygon

  xs, force = trajectory['xs'], trajectory['cfs'][:, 0]
  time = np.arange(task.horizon+1)*task.model.opt.timestep
  fig, axes = plt.subplots(3, 1, figsize=(9, 8), sharex=True)
  axes[0].plot(time, gaps*1000)
  axes[0].set_ylabel('Signed gap (mm)')
  axes[1].plot(time, gaps*1000)
  axes[1].set_ylim(-2, 3)
  axes[1].axhline(1, color='gray', linestyle='--', linewidth=.8)
  axes[1].set_ylabel('Gap near contact (mm)')
  axes[2].plot(time[:-1], force)
  axes[2].set_ylabel('Normal force (N)')
  axes[2].set_xlabel('Time (s)')
  for ax in axes:
    ax.axhline(0, color='black', linewidth=.6)
    ax.grid(alpha=.2)
  fig.suptitle('Original IpoptLiftedMultipleShooting / PushBox2d')
  fig.tight_layout()
  fig.savefig(directory/'contact.png', dpi=160)
  plt.close(fig)

  corners = np.array([[-.15, -.08], [.15, -.08], [.15, .08], [-.15, .08]])

  def box_points(x):
    angle = x[4]
    rotation = np.array([[np.cos(angle), -np.sin(angle)],
                         [np.sin(angle), np.cos(angle)]])
    return corners @ rotation.T + x[2:4]

  fig, ax = plt.subplots(figsize=(6, 6))
  ax.set_aspect('equal')
  points = np.r_[xs[:, :2], xs[:, 2:4], [[0., 0.]]]
  lower, upper = points.min(axis=0)-.2, points.max(axis=0)+.2
  ax.set_xlim(lower[0], upper[0])
  ax.set_ylim(lower[1], upper[1])
  ax.set_xlabel('x (m)')
  ax.set_ylabel('y (m)')
  ax.grid(alpha=.2)
  ax.add_patch(Polygon(corners, fill=False, linestyle='--', edgecolor='gray'))
  pusher = Circle(xs[0, :2], .03, color='red')
  box = Polygon(box_points(xs[0]), color='royalblue', alpha=.7)
  ax.add_patch(pusher)
  ax.add_patch(box)
  pusher_line, = ax.plot([], [], color='red', alpha=.4)
  box_line, = ax.plot([], [], color='royalblue', alpha=.4)
  title = ax.set_title('')

  def frame(k):
    pusher.center = xs[k, :2]
    box.set_xy(box_points(xs[k]))
    pusher_line.set_data(xs[:k+1, 0], xs[:k+1, 1])
    box_line.set_data(xs[:k+1, 2], xs[:k+1, 3])
    load = f'{force[k]:.4f} N' if k < len(force) else 'terminal state'
    title.set_text(f't={time[k]:.2f} s, gap={1000*gaps[k]:.3f} mm\nforce={load}')
    return pusher, box, pusher_line, box_line, title

  animation = FuncAnimation(fig, frame, frames=len(xs), interval=50, blit=False)
  animation.save(directory/'trajectory.gif', writer=PillowWriter(fps=20))
  frame(len(xs)-1)
  fig.savefig(directory/'terminal.png', dpi=160)
  plt.close(fig)


def main():
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument('--seed', type=int, default=0)
  parser.add_argument('--iterations', type=int, default=500)
  parser.add_argument('--exact-hessian', action='store_true',
                      help='Use full constraint curvature; contact law is unchanged.')
  parser.add_argument('--contact-iterations', type=int)
  parser.add_argument('--contact-tolerance', type=float)
  parser.add_argument('--output', type=Path,
                      default=Path('mujodico/examples/result/original_lms_push_box'))
  parser.add_argument('--verbose', action='store_true')
  args = parser.parse_args()
  jax.config.update('jax_enable_x64', True)
  args.output.mkdir(parents=True, exist_ok=True)
  task = PushBox2d(args.seed)
  if args.contact_iterations is not None:
    task.model.opt.iterations = args.contact_iterations
  if args.contact_tolerance is not None:
    task.model.opt.tolerance = args.contact_tolerance
  method = IpoptLiftedMultipleShooting(task, gauss_newton=not args.exact_hessian)
  original_update = method.solver._nlp.update_params

  def progress(stats, params):
    if stats['iter'] % 100 == 0:
      print('LMS progress:', {key: float(stats[key])
                              for key in ('iter', 'objective', 'inf_pr', 'inf_du')}, flush=True)
    return original_update(stats, params)

  method.solver._nlp.update_params = progress
  result = method.solve(dict(xs=task.xs_init, us=task.us_init),
                        iterations=args.iterations, verbose=args.verbose)
  nlp = method.solver._nlp
  z = nlp._pack(result['xs'], np.c_[result['us'], result['cfs']])
  c = nlp.constraints(z)
  cl, cu = nlp.constraint_bounds
  vl, vu = nlp.var_bounds
  violation = max(0., np.max(cl-c, initial=0), np.max(c-cu, initial=0),
                  np.max(vl-z, initial=0), np.max(z-vu, initial=0))
  gaps = signed_gaps(task, result['xs'])
  force = result['cfs'][:, 0]
  tail = slice(-20, None)
  summary = dict(
      method='IpoptLiftedMultipleShooting', seed=args.seed,
      requested_iterations=args.iterations, recorded_iterations=len(result['history']),
      status=result['status'], objective=nlp.objective(z),
      gauss_newton=not args.exact_hessian,
      contact_iterations=int(task.model.opt.iterations),
      contact_tolerance=float(task.model.opt.tolerance),
      nlp_violation=float(violation), solve_time=result['solve_time'],
      contact_law='original_hunt_crossley',
      task_smoothing=task.contact_smoothing,
      transcription_smoothing=task.contact_smoothing*.001,
      last_second_gap_mm_min=float(gaps[:-1][tail].min()*1000),
      last_second_gap_mm_max=float(gaps[:-1][tail].max()*1000),
      last_second_force_N_min=float(force[tail].min()),
      last_second_force_N_max=float(force[tail].max()),
      last_second_force_N_mean=float(force[tail].mean()),
      last_second_touch_stages=int((gaps[:-1][tail] <= .001).sum()),
      touch_stages_force_below_1N=int(((gaps[:-1] <= .001) & (force <= 1.)).sum()),
      touch_stages_force_below_point1N=int(((gaps[:-1] <= .001) & (force <= .1)).sum()),
      gaps_m=gaps.tolist(), force_N=force.tolist())
  np.savez_compressed(args.output/'trajectory.npz', xs=result['xs'], us=result['us'],
                      cfs=result['cfs'], gaps=gaps, status=result['status'])
  (args.output/'summary.json').write_text(json.dumps(summary, indent=2)+'\n')
  print(json.dumps({k: v for k, v in summary.items() if k not in ('gaps_m', 'force_N')},
                   indent=2), flush=True)
  save_visuals(task, result, gaps, args.output)


if __name__ == '__main__':
  main()
