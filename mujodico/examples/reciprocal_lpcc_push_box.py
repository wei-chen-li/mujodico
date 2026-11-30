"""Run the reciprocal-smoothed LPCC directly at an original LMS trajectory."""
import argparse
import json
from pathlib import Path

import jax
import numpy as np

from mujodico.examples.methods.mosek_reciprocal_lms import MosekReciprocalLMS
from mujodico.examples.tasks.push_box_2d import PushBox2d


def main():
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument('--baseline', type=Path, required=True,
                      help='trajectory.npz saved by lms_push_box_baseline first.')
  parser.add_argument('--seed', type=int, default=0)
  parser.add_argument('--contact-law', choices=['hunt-crossley', 'undamped'],
                      default='hunt-crossley')
  parser.add_argument('--radii', type=float, nargs='+', default=[.001, .01])
  parser.add_argument('--iterations', type=int, default=500)
  parser.add_argument('--time-limit', type=float, default=30.)
  parser.add_argument('--output', type=Path,
                      default=Path('mujodico/examples/result/reciprocal_lpcc_push_box'))
  args = parser.parse_args()
  jax.config.update('jax_enable_x64', True)
  args.output.mkdir(parents=True, exist_ok=True)
  with np.load(args.baseline) as data:
    original = {key: data[key].copy() for key in ('xs', 'us', 'cfs')}
  task = PushBox2d(args.seed)
  method = MosekReciprocalLMS(task, contact_law=args.contact_law)
  nominal = method.initialize(original)
  xs, ws = method.nlp._unpack(nominal)
  assert np.array_equal(xs, original['xs'])
  assert np.array_equal(ws[:, :task.nu], original['us'])
  before = method.metrics(nominal)
  print('Original LMS nominal:', {k: v for k, v in before.items()
                                  if k not in ('actual_gap_m', 'normal_force_N')}, flush=True)
  final, history = method.improve(nominal.copy(), radii=args.radii,
                                  iterations=args.iterations, time_limit=args.time_limit)
  after = method.metrics(final)
  xs, ws = method.nlp._unpack(final)
  np.savez_compressed(args.output/'trajectory.npz', xs=xs, us=ws[:, :task.nu],
                      cfs=ws[:, task.nu:task.nu+method.trans.ncontacts]/task.model.opt.timestep,
                      z=final, original_nominal=nominal)
  summary = dict(baseline=str(args.baseline), seed=args.seed,
                 contact_law=args.contact_law, smoothing=task.contact_smoothing*.001,
                 direct_original_lms_initialization=True,
                 complementarity_meaning='reciprocal linear/rational regions',
                 radii=args.radii, before=before, after=after, lpcc_history=history)
  source_summary = args.baseline.parent/'summary.json'
  if source_summary.exists():
    summary['original_solver'] = json.loads(source_summary.read_text())
  (args.output/'summary.json').write_text(json.dumps(summary, indent=2)+'\n')

  import matplotlib
  matplotlib.use('Agg')
  import matplotlib.pyplot as plt
  fig, axes = plt.subplots(3, 1, figsize=(9, 8), sharex=True)
  for label, result in [('Original LMS', before), ('After LPCC validation', after)]:
    time = np.arange(len(result['actual_gap_m']))*task.model.opt.timestep
    axes[0].plot(time, 1000*np.array(result['actual_gap_m']), label=label)
    axes[1].plot(time, 1000*np.array(result['actual_gap_m']))
    axes[2].plot(time[:-1], result['normal_force_N'])
  axes[0].set_ylabel('Signed gap (mm)')
  axes[0].legend()
  axes[1].set_ylim(-2, 3)
  axes[1].set_ylabel('Gap near contact (mm)')
  axes[2].set_ylabel('Normal force (N)')
  axes[2].set_xlabel('Time (s)')
  for ax in axes:
    ax.axhline(0, color='black', linewidth=.6)
    ax.grid(alpha=.2)
  fig.tight_layout()
  fig.savefig(args.output/'comparison.png', dpi=160)
  plt.close(fig)


if __name__ == '__main__':
  main()
