# General-purpose solver fixes: experiments and mechanisms

Status: complete. All experiment batch allocations have been released.
Completed configurations and stopped screens are distinguished below.

## What was tried

1. Constrain the existing terminal success metric, either directly or by
   decreasing its tolerance. Keep the original objective and target.
2. Give elastic restoration access to dynamics defects through temporary
   virtual controls constrained to zero in the original problem, with bounded
   normalized restoration steps and a fixed initial state.
3. Extend structurally selected robot/object contacts using a bounded tail
   with a length determined by object dimensions, independently of smoothing.
   Remove the artificial tail through continuation.
4. Use residual acceptance, rollback, smaller homotopy steps and a secant
   predictor. Additional checks select an initial model by replay agreement
   and admit a verified feasible initial point before tightening the goal.

All controls start at zero. Environment seeds define evaluation instances;
they are not sampled initial controls. The composed variants reuse only this
experiment's own preceding zero-start PLF-V result, verify its physical replay,
and include its time and iterations. No witness, contact schedule, intermediate
object target, finger-specific acquisition reward or new cost weight is used.
The PLF-V comparisons retain the same pre-existing reference recipe.

## Interpreting the comparisons

The D/H/M/T/F/Z experiments use a separate lifted-IP driver. Its baseline is
substantially weaker than the established PLF-V recipe, including on cube lift.
These experiments test formulations and mechanisms; their absolute solve rates
must not be compared directly with historical PLF-V percentages. Restoration and bounded contact reach are also tested directly
in PLF-V. C/A experiments
test a constrained corrector following PLF-V discovery.

The primary matched screen uses seeds 0 and 1. Tool tasks and the expensive
full-contact-curvature/feasible-start checks use seed 0. Repeated methods on
the same seed are paired configurations, not independent task instances.
Success always means the original metric is below 0.01 after a full-law
physical rollout with controls clipped to the original actuator bounds.

## Completed outcomes

Completed 119 main-screen configuration runs. Early calibration and smoke
runs are retained outside this count. No completed stack or Allegro configuration
solves a previously unsolved evaluation instance. Forty-three redundant cold-IP
replications and superseded coarse-model handoffs were stopped after the primary
checks; they are preserved separately and excluded from completed denominators.
Two earlier LPEC integration crashes were fixed and rerun, also excluded.
The three successes in the completed table repeat the same known cube-lift
instance under baseline, inertia repair and restoration; they are not three
independent new successes.

The matched direct PLF-V results are:

| PLF-V configuration | Cube lift | Stack |
|---|---:|---:|
| Baseline | 1/2 | 0/2 |
| Initial-inertia repair | 1/2 | 0/2 |
| Dynamics restoration | 1/2 | 0/2 |
| Bounded contact tail | 0/2 | 0/2 |

Metrics below are lower-is-better; success requires less than 0.01.

| Task, seed | Baseline | Inertia repair | Restoration | Contact tail |
|---|---:|---:|---:|---:|
| GripperCubeLift, 0 | 0.00202891 | 0.00202891 | 0.00202891 | 0.57040945 |
| GripperCubeLift, 1 | 0.60477206 | 0.60477206 | 0.60477206 | 0.56087263 |
| GripperCubeStack, 0 | 0.36024364 | 0.36024364 | 0.52660549 | 0.55569478 |
| GripperCubeStack, 1 | 0.39611562 | 0.39611562 | 0.39611562 | 0.83619641 |

Independent full-law replays reproduce all 16 metrics within 2.1e-11. No
control clipping is needed. The bounded tail regresses the known cube-lift
success and worsens both stack instances. These versions should remain
experimental.

## Mechanistic findings

### 1. Endpoint feasibility does not yet yield physical feasibility

The endpoint constraint can make the lifted endpoint look successful while
physical dynamics consistency remains unsatisfied. For example, H_MODEL on bar
seed 0 reaches lifted endpoint metric 0.00889, but that iterate's physical
replay is 1.03885 and its maximum temporary dynamics variable is 0.6823.
H_REACH similarly reaches 0.00889 in lifted states, with replay 1.0833 and
maximum temporary dynamics variable 0.7031. These also dominate the reported
equality maximum; that maximum must not be described as a contact-force error.
Neither is a solved grasp. Keeping the goal hard during
restoration is implemented and validated, but does not resolve this gap.

### 2. Restoration changes have not improved the established solver

The separately ablated initial-inertia correction gives the same trajectories
and metrics as the baseline on both cube-lift and both stack instances. The
full restoration changes preserve cube-lift seed 0's success, but stack seed 0
worsens from 0.36024364 to 0.52660549. These are bounded screening runs, not a
precise solve-rate estimate for the longer historical recipe.

The initial-inertia defect itself is real: a compiled scalar reproducer
rejects a finite positive factorization because it tests hard initial rows
using reciprocal-tiny values. Projecting onto elastic initial coordinates
fixes the reproducer. Its neutrality in the matched robot runs means it
cannot be presented as the explanation for their failures.

### 3. Contact reach shows partial acquisition progress

Some physical bar trajectories bring the thumb into contact but still lack
opposed near-contact geometry with another finger. The best H_BASE seed-0
bar trajectory lifts only about 2.34 mm toward an 80 mm target. A thumb touch
and a successful grasp must be distinguished. Near-contact geometry is only
a diagnostic; it is not a force-closure certificate or success criterion.
There is a positive partial exception: H_REACH on bar seed 1 improves the
physical metric from H_BASE's approximately 0.6384 to 0.5391 and lifts 9.49 mm.
A separate full-law force replay confirms 34 timesteps of loaded opposing
contacts, with one pair sustained for 0.96 s (each contact above 5% of object
weight and normal opposition above 0.3). This supports improved acquisition
on that instance, but is far short of the 80 mm lift. It is not a solved task
or a general solve-rate improvement. Loaded opposition starts at 1.12 s
of a 3 s horizon. Afterward, the wrist descends 17.9 mm while the object rises
another 7.38 mm: this trajectory acquires opposition but does not convert it
into upward transport. The object also finishes 65.6 degrees away from its
target orientation. Loaded opposition is progress in contact acquisition;
it does not establish a stable grasp or controlled lift. See
`results/grasp_diagnosis.json` and `results/plan_analysis.jsonl`.

The matched hammer and screwdriver screens retain resting-object solutions
rather than accomplishing the required reorientation.

### 4. A continuation model needs a feasible branch to follow

Most initial adaptive screens cannot accept their first point. Merely
preventing bad parameter updates does not produce a feasible starting branch.
The strongest mass/inertia relaxation also changes the zero-control rest
behavior: on capsule carry it tips the manipulated object, moving it about
60 mm horizontally and dropping it 54 mm before any optimization.

The model-adequacy check exposes a similar problem when handing off the stack
incumbent. With its controls fixed, the coarsest model has maximum normalized
path discrepancy 36.7. Smoothing 0.001 still has discrepancy 0.294; smoothing
1e-6 reduces it to 0.0061. The gate selects that sharper model. All six A handoffs (three variants on
both stack seeds) retain the original
PLF-V physical metrics, with zero improvement. Z checks separately test cold
continuation
starting from a verified feasible zero-control point. Z2 also retains any
already feasible new-stage predictor before evaluating corrector iterates.
All three Z2 initial trajectories are admitted. Final accepted homotopy
progress is 0 for stack and cube lift, and 0.0104167 for bar, followed by
step-size termination. None solves its task.
The screening corrector accepts maxima at 1e-3, stops when a homotopy step
falls below 1/128, and uses at most 12 stages (400 initial/100 subsequent IP
iterations). Those are global prototype limits, not a proof that no finer
continuation or different feasibility method could succeed.

## Validation and audit

The following numerical checks pass:

- The virtual-control formulation preserves a known original optimum with
  zero virtual controls, and can repair a forced dynamics defect.
- A held endpoint remains hard during restoration and a small constrained
  problem recovers its known solution.
- Contact-tail derivatives agree with automatic differentiation; impulses
  are nonnegative, the SAP velocity Hessian is positive semidefinite, and
  zero tail weight exactly recovers the original law.
- Model continuation uses consistent force computation/application at
  realism 0, 0.5 and 1, with exact recovery of the original endpoint model.
- Both LPEC matrix/linearization implementations accept the physical view
  of an IP problem augmented with restoration variables.

Original failed-inertia diagnostics, stopped early curvature calibrations,
and two LPEC integration crashes are retained separately from completed
task outcomes. The affected LPEC cases are rerun as XR2 after fixing the
physical/augmented-variable boundary. See `EXPERIMENTS.md` for protocol changes.

An early optional `physical_dyn` readout had an auxiliary-displacement sign
error. Version-1 histories retain that raw field for provenance. Collection
omits it from mechanism summaries. Contact/dynamics residuals, physical
replays, optimization, continuation decisions and success counts are unaffected.

## Artifacts

- `results/completed.csv`: per-configuration outcomes, budgets and sources.
- `results/completed_table.md`: paired task/arm/seed table.
- `results/mechanisms.json`: closest lifted-goal iterates and physical replays.
- `results/plan_analysis.jsonl`: geometry and motion of saved physical plans.
- `results/*_queue.jsonl`: exact commands and environments.
- `results/jobs.json`: only this experiment's resource IDs.
- `results/stopped_screen.json`: stopped run IDs and the triage rationale.
- `results/incomplete_snapshot.json`: preserved stopped/error histories and incumbents.
- `results/existing_replay_verification.json`: independent matched-output verification.
- `results/resource_accounting.psv`: scheduler allocation accounting.
- `results/source_manifest_final.json`: final experimental script hashes.
- `results/logs/`: validation, solver and scheduler logs.

Regenerate tables from the repository root with
`python3 mujodico/docs/handoff_2026-11-27_general/scripts/collect_results.py`.

The `eq` diagnostic combines physical constraint-force equalities and
zero-virtual-control equalities; its components have different units. The
separate `auxiliary` field identifies the temporary-control magnitude. New
rows additionally report `constraint_force_eq`, covering contacts and other
physical constraint forces. Dynamics maxima also combine raw state units.
The acceptance tolerances and scaling are global prototype choices; these
screens do not falsify every possible normalized restoration implementation.

![Physical partial lift and wrist motion](results/partial_bar_grasp.png)

Scheduler accounting confirms a maximum of three concurrent GPU nodes and
three GPU allocations. Exact batch resource times are in
`results/resource_summary.json`. The user's pre-existing interactive allocation
and unrelated jobs were left alone.

No experimental change has been adopted as a production default.
