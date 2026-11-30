"""Audit every affine complementarity pair in a MOSEK LPCC solution."""
import argparse
import csv
import json
from pathlib import Path

import jax
import numpy as np

from mujodico import trajopt
from mujodico.examples.methods.mosek_reciprocal_lms import MosekReciprocalLMS
from mujodico.examples.tasks.push_box_2d import PushBox2d


def stage_ranges(mask):
  edges = np.diff(np.r_[False, mask, False].astype(int))
  return [[int(a), int(b-1)] for a, b in
          zip(np.flatnonzero(edges == 1), np.flatnonzero(edges == -1))]


def main():
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument('--baseline', type=Path, default=Path(
      'mujodico/examples/result/original_lms_push_box/default500/trajectory.npz'))
  parser.add_argument('--seed', type=int, default=0)
  parser.add_argument('--rho', type=float, default=.05)
  parser.add_argument('--tolerance', type=float, default=1e-9)
  parser.add_argument('--output', type=Path, default=Path(
      'mujodico/examples/result/reciprocal_lpcc_push_box/branch_audit'))
  args = parser.parse_args()
  jax.config.update('jax_enable_x64', True)
  args.output.mkdir(parents=True, exist_ok=True)
  with np.load(args.baseline) as data:
    trajectory = {key: data[key].copy() for key in ('xs', 'us', 'cfs')}
  task = PushBox2d(args.seed)
  method = MosekReciprocalLMS(task)
  nominal = method.initialize(trajectory)
  result = trajopt.solve_lpcc(method.nlp, nominal, method.pairs, args.rho)
  if result.direction is None:
    raise RuntimeError(f'No valid LPCC solution: {result.status}')
  tol = args.tolerance
  alpha, beta = result.alpha, result.beta
  nominal_alpha = nominal[method.pairs[:, 0]]
  nominal_beta = method.nlp.constraints(nominal)[method.pairs[:, 1]]
  selected_linear = result.active & (alpha > tol)
  biactive = (abs(alpha) <= tol) & (abs(beta) <= tol)
  strict_linear = (alpha > tol) & (abs(beta) <= tol)
  strict_reciprocal = (abs(alpha) <= tol) & (beta > tol)
  invalid = ~(biactive | strict_linear | strict_reciprocal)
  records = []
  for i, (a, b) in enumerate(zip(alpha, beta)):
    stage, factor = divmod(i, 2)
    records.append(dict(
        stage=stage, time_s=stage*float(task.model.opt.timestep), factor=factor+1,
        nominal_a=float(nominal_alpha[i]), nominal_b=float(nominal_beta[i]),
        lpcc_a=float(a), lpcc_b=float(b),
        raw_binary_linear=bool(result.active[i]),
        branch='biactive' if biactive[i] else 'linear_b_zero' if strict_linear[i]
               else 'reciprocal_a_zero' if strict_reciprocal[i] else 'invalid',
        nonlinear_branch_assignment='linear' if selected_linear[i] else 'reciprocal'))
  with (args.output/'pairs.csv').open('w', newline='') as stream:
    writer = csv.DictWriter(stream, fieldnames=list(records[0]))
    writer.writeheader()
    writer.writerows(records)
  factors = []
  for factor in range(2):
    sl = slice(factor, None, 2)
    a, b = alpha[sl], beta[sl]
    factors.append(dict(
        factor=factor+1, meaning='normal gap factor' if factor == 0 else 'velocity damping factor',
        strict_linear_ranges=stage_ranges(strict_linear[sl]),
        strict_reciprocal_ranges=stage_ranges(strict_reciprocal[sl]),
        biactive_ranges=stage_ranges(biactive[sl]),
        selected_linear_ranges=stage_ranges(selected_linear[sl]),
        selected_reciprocal_ranges=stage_ranges(~selected_linear[sl]),
        strict_linear_count=int(strict_linear[sl].sum()),
        strict_reciprocal_count=int(strict_reciprocal[sl].sum()),
        biactive_count=int(biactive[sl].sum()),
        raw_binary_linear_count=int(result.active[sl].sum()),
        nominal_linear_count=int((nominal_alpha[sl] > tol).sum()),
        selected_branch_changes=int(((nominal_alpha[sl] > tol) != selected_linear[sl]).sum()),
        max_abs_product=float(np.max(abs(a*b))),
        minimum_a=float(a.min()), minimum_b=float(b.min())))
  summary = dict(rho=args.rho, tolerance=tol, status=result.status,
                 objective=result.objective, bound=result.bound,
                 max_linear_violation=result.violation, invalid_pairs=int(invalid.sum()),
                 pair_count=len(alpha), range_endpoints='inclusive, zero-based stages',
                 factors=factors)
  (args.output/'summary.json').write_text(json.dumps(summary, indent=2)+'\n')
  np.savez_compressed(args.output/'lpcc_solution.npz', nominal=nominal,
                      direction=result.direction, alpha=alpha, beta=beta,
                      binary=result.active, selected_linear=selected_linear)
  print(json.dumps(summary, indent=2), flush=True)


if __name__ == '__main__':
  main()
