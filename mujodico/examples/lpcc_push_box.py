"""Headless, reproducible PushBox2d LPCC experiment (no visualizer server)."""
import argparse
import json
from pathlib import Path
import platform

import jax
import numpy as np

from mujodico.examples.methods.ipopt_lifted_multiple_shooting import IpoptLiftedMultipleShooting
from mujodico.examples.methods.mosek_compliant_lms import MosekCompliantLMS
from mujodico.examples.tasks.push_box_2d import PushBox2d


def plot_result(path, baseline, final, *, baseline_label='Matched ReLU baseline',
                final_label='LPCC + branch NLP', timestep=.05):
  import matplotlib
  matplotlib.use('Agg')
  import matplotlib.pyplot as plt
  fig, axes = plt.subplots(3, 1, figsize=(10, 8), sharex=True)
  for label, data in [(baseline_label, baseline), (final_label, final)]:
    time = np.arange(len(data['actual_gap']))*timestep
    axes[0].plot(time, np.asarray(data['actual_gap'])*1000, label=label)
    axes[1].plot(time, np.asarray(data['predicted_gap'])*1000, label=label)
    axes[2].plot(time, data['normal_force'], label=label)
  axes[0].set_ylabel('Actual gap (mm)')
  axes[1].set_ylabel('Predicted gap (mm)')
  axes[2].set_ylabel('Normal force (N)')
  axes[2].set_xlabel('Time (s)')
  for ax in axes:
    ax.axhline(0, color='black', linewidth=.5)
    ax.grid(alpha=.2)
  axes[0].legend()
  fig.tight_layout()
  fig.savefig(path, dpi=160)
  plt.close(fig)


def main():
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument('--seeds', type=int, nargs='+', default=[0])
  parser.add_argument('--iterations', type=int, default=1000)
  parser.add_argument('--rounds', type=int, default=2)
  parser.add_argument('--radii', type=float, nargs='+', default=[.01, .05, .2])
  parser.add_argument('--time-limit', type=float, default=30.)
  parser.add_argument('--output', type=Path)
  parser.add_argument('--verbose', action='store_true')
  parser.add_argument('--resume-baseline', action='store_true',
                      help='Reuse and recheck a saved matched feasible baseline.')
  parser.add_argument('--direct', action='store_true',
                      help='Linearize the hard ReLU MPCC at the Hunt–Crossley LMS trajectory.')
  parser.add_argument('--lms-iterations', type=int,
                      help='LMS iteration cap for a fresh trajectory (default in direct mode: 500).')
  args = parser.parse_args()
  if args.direct and args.resume_baseline:
    parser.error('--direct uses the original LMS trajectory instead of --resume-baseline')
  if args.output is None:
    name = 'direct_relu' if args.direct else 'lpcc_push_box'
    args.output = Path('mujodico/examples/result') / name
  jax.config.update('jax_enable_x64', True)
  args.output.mkdir(parents=True, exist_ok=True)
  for seed in args.seeds:
    task = PushBox2d(seed)
    source = args.output/f'original_lms_seed{seed}.npz'
    if source.exists():
      with np.load(source) as data:
        initial = {key: data[key].copy() for key in ('xs', 'us', 'cfs')}
        lms_status = str(data['status']) if 'status' in data else 'unknown'
        lms_violation = float(data['nlp_violation']) if 'nlp_violation' in data else None
    else:
      original = IpoptLiftedMultipleShooting(task)
      lms_iterations = args.lms_iterations
      if lms_iterations is None:
        lms_iterations = 500 if args.direct else args.iterations
      result = original.solve(dict(xs=task.xs_init, us=task.us_init),
                              iterations=lms_iterations, verbose=args.verbose)
      initial = {key: result[key] for key in ('xs', 'us', 'cfs')}
      lms_status = result['status']
      nlp = original.solver._nlp
      z = nlp._pack(initial['xs'], np.c_[initial['us'], initial['cfs']])
      c = nlp.constraints(z)
      cl, cu = nlp.constraint_bounds
      vl, vu = nlp.var_bounds
      lms_violation = float(max(0., np.max(cl-c), np.max(c-cu),
                                np.max(vl-z), np.max(z-vu)))
      np.savez_compressed(source, **initial, status=lms_status, nlp_violation=lms_violation)
      del original
    method = MosekCompliantLMS(task)
    if args.direct:
      nominal, candidate, history, proposals = method.direct_search(
          initial, radii=args.radii, iterations=args.iterations,
          time_limit=args.time_limit, verbose=args.verbose)
      baseline = method.metrics(nominal)
      final = method.metrics(candidate) if candidate is not None else None
      summary = dict(seed=seed, nominal_law='hunt_crossley', lms_status=lms_status,
                     lms_nlp_violation=lms_violation,
                     lpcc_law='undamped_unsmoothed_compliant_relu',
                     baseline=baseline, best_feasible_branch=final, lpcc_history=history)
      (args.output/f'direct_summary_seed{seed}.json').write_text(
          json.dumps(summary, indent=2)+'\n')
      if candidate is not None:
        proposals['best_feasible_branch'] = candidate
      np.savez_compressed(args.output/f'direct_trajectories_seed{seed}.npz',
                          nominal=nominal, **proposals)
      plot_metrics, plot_label = final, 'Feasible ReLU branch NLP'
      if plot_metrics is None:
        trials = [record for record in history if 'trial_metrics' in record]
        if trials:
          trial = min(trials, key=lambda record: record['linear_objective'])
          plot_metrics = trial['trial_metrics']
          plot_label = f"Unpolished LPCC candidate (radius {trial['rho']:g})"
      if plot_metrics is not None:
        plot_result(args.output/f'direct_contact_seed{seed}.png', baseline, plot_metrics,
                    baseline_label='Hunt–Crossley LMS iterate', final_label=plot_label,
                    timestep=float(task.model.opt.timestep))
      continue
    baseline_path = args.output/f'baseline_seed{seed}.npz'
    if args.resume_baseline and baseline_path.exists():
      with np.load(baseline_path) as data:
        baseline = data['z'].copy()
        warm_history = json.loads(str(data['warm_history'])) if 'warm_history' in data else []
      if method.metrics(baseline)['mpcc_violation'] > 1e-6:
        raise RuntimeError('Saved baseline fails the current model feasibility check.')
    else:
      baseline, warm_history = method.warm_start(
          initial, iterations=args.iterations, verbose=args.verbose)
      np.savez_compressed(baseline_path, z=baseline,
                          warm_history=json.dumps(warm_history))
    final, history = method.improve(
        baseline.copy(), radii=args.radii, rounds=args.rounds,
        iterations=args.iterations, time_limit=args.time_limit, verbose=args.verbose)
    baseline_metrics, final_metrics = method.metrics(baseline), method.metrics(final)
    xs, ws = method.nlp._unpack(final)
    np.savez_compressed(args.output/f'lpcc_seed{seed}.npz', z=final, xs=xs,
                        us=ws[:, :task.nu], impulses=ws[:, task.nu:])
    summary = dict(seed=seed, contact_law='undamped_unsmoothed_compliant_relu',
                   horizon=task.horizon, timestep=float(task.model.opt.timestep),
                   iterations=args.iterations, rounds=args.rounds,
                   baseline_reused=bool(args.resume_baseline),
                   python_version=platform.python_version(), jax_version=jax.__version__,
                   radii=args.radii, time_limit=args.time_limit,
                   baseline=baseline_metrics, final=final_metrics,
                   warm_history=warm_history, lpcc_history=history)
    (args.output/f'summary_seed{seed}.json').write_text(json.dumps(summary, indent=2)+'\n')
    plot_result(args.output/f'contact_seed{seed}.png', baseline_metrics, final_metrics)
    print('Seed', seed, 'objective:', baseline_metrics['objective'], '->',
          final_metrics['objective'], 'separated stages:', baseline_metrics['separated_stages'],
          '->', final_metrics['separated_stages'], flush=True)
  # Preserve seed summaries from earlier invocations into the same directory.
  pattern = 'direct_summary_seed*.json' if args.direct else 'summary_seed*.json'
  summaries = [json.loads(path.read_text())
               for path in sorted(args.output.glob(pattern))]
  (args.output/'summary.json').write_text(json.dumps(summaries, indent=2)+'\n')


if __name__ == '__main__':
  main()
