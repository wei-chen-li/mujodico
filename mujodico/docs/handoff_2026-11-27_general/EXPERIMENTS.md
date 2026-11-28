# General solver experiments, 2026-11-27

User authorized trying proposals 1–4: endpoint feasibility continuation,
dynamics-capable restoration, contact reach separated from impulse strength,
and residual-controlled predictor–corrector continuation. CPU allocations
unrestricted, at most three GPU nodes. No sampling, witnesses, informed
initial controls, contact-guiding costs, or intermediate motion goals.

All new code is in this directory. This experiment does not edit shared production sources/drivers. Existing-driver experiments use process-local patches.

## Implementations

1. `scripts/general_solver.py`: adds the existing terminal success metric as
   a stage inequality on the last predicted state. A clock with fixed initial
   value and hard dynamics selects the last interval. Original task cost,
   orientation scoring, rest conditions, other-object scores are retained.
   `fixed` uses 0.009 throughout. `adaptive` decreases only the tolerance on
   the same final target, ending at 0.009; it supplies no intermediate pose.
2. Dynamics auxiliaries `v`: `x_next = f(x,w) + D v`, with equality `v = 0`.
   In normal mode this is the original NLP. During elastic restoration the
   new equalities allow dynamics defects to be repaired. Initial state stays
   hard. Restoration steps are bounded in scaled primal coordinates.
3. `scripts/reach_law.py`: identifies robot/free-object contact pairs from
   the kinematic tree. For separated contacts, blends to an exponential tail
   whose length is object diameter and whose total static normal impulse is
   capped at object weight times timestep. Pyramidal edge impulses remain
   positive; their analytic velocity derivative remains nonpositive. Support
   contacts are excluded structurally, without naming a finger or object.
   Near-field blending is 2 mm; velocity scale is 0.05 m/s. These are global
   prototype parameters, not established defaults. Both enlarged reach and
   artificial impulses vanish with the continuation weight/smoothing. True
   models (negative planning marker) are untouched.
4. `scripts/run_general.py`: warm-started continuation with a secant
   predictor after two accepted points, nonlinear IP corrector, residual
   acceptance and rollback/step halving. Smoothing goes 1 -> 0.001 and reach
   weight 1 -> 0. The endpoint constraint stays active. `scripts/model_law.py`
   additionally continues mass, inertia and contact normals. MuJoCo reference
   fields are tabulated on nine physical models and interpolated between
   them; endpoints are exact. A constant state coordinate carries realism
   through force computation and force application. Normal blur preserves
   true gaps/points. The broader arms are recorded separately under `M_`.

## Additional defect found during validation

The original KKT `_initial_inertia` applies the restoration soft-row check
to every initial coordinate, even when `De0 == 0` (hard initial state).
Its reciprocal-tiny construction produces a false inertia failure in the
compiled conditional on the scalar reproducer: stage inertia is true,
initial inertia is false, all factor arrays are finite, V0 = 0.8524.
Inertia correction runs to 1e40 without fixing that failure.

`fix_initial_inertia()` projects the check onto elastic initial coordinates;
fixed coordinates receive an identity block and no reciprocal-tiny value.
It is process-local and separately tested as arm I/XI. This is a validated
numerical defect; its contribution to the robot-task failures is unmeasured
until the ablations finish.

## Validation completed before releasing the queue

- Original and auxiliary linear-control problems converge to the same
  optimum; virtual dynamics controls are zero in the accepted solution.
- A forced restoration admits a finite search direction with the initial
  inertia repair. Its auxiliary equality has a positive elastic diagonal;
  a virtual-control correction can cancel dynamics defects at fixed x/u.
- Contact-law analytic velocity derivatives match automatic derivatives;
  impulses are nonnegative, the SAP velocity Hessian is PSD, and weight zero
  exactly reproduces both original impulses and derivatives.
- Capsule robot smoke: consistent initial rollout has dynamics residual
  4.1e-15; one constrained IP step completes without an auxiliary defect.

Logs: `results/logs/validate_fixed.log`, `validate_reach.log`, `smoke_r.log`.
The deliberately failing original-inertia reproducer is preserved in
`validate.log`, including finite-factor/stage-inertia diagnostics.

## First pilot matrix

Four environment seeds per arm, all-zero controls. These are screening runs,
not reliable solve-rate estimates. Eight stages, up to 180 IP iterations per
stage, exact Lagrangian curvature, full constraint-force law.

| Arm | Change |
|---|---|
| B | Original IP, fixed smoothing ladder |
| I | B plus initial-inertia repair only |
| R | B plus inertia repair, dynamics auxiliaries and restoration step bound |
| G | Original IP plus fixed endpoint success constraint |
| GR | G plus restoration changes |
| GRL | GR plus bounded long-reach contact law |
| ALL | GRL plus adaptive predictor–corrector continuation |
| ALLA | ALL with tolerance continuation on the same endpoint |

CPU: GripperCapsuleCarry, GripperCubeStack, GripperCubeLift (96 runs).
GPU: AllegroBarLift (32 runs). Tool tasks and confirmation seeds follow only
if acquisition/feasibility diagnostics justify extending the screen.

The separate existing-driver matrix tests XB (baseline), XI (initial-inertia
repair), XR (all restoration changes), four seeds each on cube lift and stack.
It uses the existing two-stage box recipe, modest fixed cycle budgets and
two LPEC rounds; comparisons must be made within this matrix, not directly
against the longer historical benchmark. Every run still starts at zero.

## Operations and outcomes

Job IDs are in `results/jobs.json`. Atomic queue claims are in
`results/*_queue.claimed`; process exit statuses are in
`results/finished.jsonl`. Only these jobs/processes belong to this experiment.
Other jobs in the account and the shared checkout must be left alone.

Run from repository root:

```
.venv/bin/python mujodico/docs/handoff_2026-11-27_general/scripts/summarize.py
```

Each completed generic solve writes its history, configuration and true-law
result to `results/pilot/<arm>_<task>_<seed>.json`; NPZ files contain controls,
the exact-law replay, and the working trajectory. A replay below the original
0.01 metric is counted; a low relaxed metric alone is never a solve.
History reports contact consistency, dynamics, physical dynamics without
auxiliaries, initial-state error, endpoint/inequality violation, and full-path
replay mismatch. Joint excursions are saved for acquisition diagnostics.

### Calibration correction

The initial generic screen used full contact-law curvature. The established
exploration recipe uses dynamics curvature only (`hess=[1,0,0]`). Its first
CPU read-outs were expensive and physically infeasible; those twelve CPU
calibration processes were explicitly stopped, without counting them as
failed solves. The completed full-curvature Allegro baseline is retained in
`results/pilot` (0/1). This calibration is not pooled with the main comparison.

The main screen has labels prefixed `D_`, writes `results/pilot_dynamics`,
and passes `--hessian-rows dynamics --select feasible-cost`. It retains the
original cost and exact dynamics curvature, uses first-order contact-law
constraints, and selects by the original objective once feasibility meets
tolerance. Initial queues are preserved as `*_queue_v1.jsonl`.

The standalone inertia reproducer is `scripts/reproduce_initial.py`:
original False, repaired True; hard, elastic and mixed-coordinate regression
cases pass. The first existing-driver cube seed is identical in XB/XI/XR:
metric 0.002028906954449478, 240 exploration + 6 refinement iterations. That
seed does not discriminate restoration behavior.

One H200 allocation had CUDA_ERROR_NO_DEVICE despite NVML visibility. It
was released; a replacement on another node passes CUDA preflight. Its
startup failures were archived separately and are not task failures.

### Model and held-endpoint screens

`validate_model.py` confirms law/application consistency at realism 0, 0.5,
and 1, and agreement with the unpatched model at 1 (1e-10 tolerance).
`smoke_model.log` contains a completed robot IP step. Coarse initial dynamics
defect is 5.6e-16, with zero dynamics auxiliaries.

The M screen uses a 400-iteration initial exploration and 100-iteration
correctors (12 stages). It compares mass, inertia, both, contact reach,
normal blur, adaptive vs fixed model changes and endpoint tolerance
continuation. Constants 0.3 mass and 10 inertia are global prototype choices
from the preceding experiments; they apply to all free bodies, not named
task objects. Full-law replay remains the only success criterion.

The first endpoint version allowed generic restoration to soften the goal
row, undermining goal-held physical correction. H arms keep that row hard
while dynamics/contact rows are elastic. The existing solver had assumed
every path row was elastic; the subclass now honors masks in its violation
function. `validate_held_goal.log` checks the mask and recovers a known
endpoint-constrained optimum.

H arms use the established solver's choice of no duplicate state-range
inequalities; joint limits/equalities remain in the full physical force law.
H_SOFT and H_ALL differ only in whether the endpoint is elastic during
restoration. H_BASE/H_REACH/H_MODEL/H_ALL ablate physical relaxations;
H_ADAPT continues tolerance on the same endpoint. All newer control readouts
are clipped to original actuator bounds before simulation and saving.

The main D/M/H screens now use two evaluation seeds per arm. Four-seed
queues are retained for confirmation rather than spending that compute
before a mechanism or solve improves. Unclaimed model work is shared with
the CPU pool. Completed full-curvature calibration runs remain separate;
explicitly stopped calibration runs are not counted as failed solves.

Current resource IDs are in `results/jobs.json`. At most three GPUs are
active, each with a preflight check.

### Existing-solver composition and further checks

Goal/reach/model experiments use a separate constrained lifted-IP driver;
they are not direct PLF-V solve-rate ablations. The restoration experiments
are integrated into PLF-V. To test whether the endpoint formulation is useful
after discovery, `run_composed.py` implements zero-start PLF-V followed by the
constrained corrector. Its default reruns the first stage from zero. The
experiment's `--reuse-experiment-prefix` shares this experiment's own already
computed zero-start prefix across controlled ablations; it validates
`cfg.warm == pip`, `cfg.from_us is None`, task/seed, plan hash and true-law
replay. No witness or manually selected grasp is supplied. Prefix time and
reported iterations are included in `total_time`/`total_iterations`.

C_GOAL/C_REACH/C_ALL test endpoint correction, long reach, and full model
continuation after the same PLF-V incumbent. The first stack prefix has metric
0.36024364038036105 versus approximately 5.3 at zero controls. These composed
results are in `results/composed`, with complete prefix provenance per row.

AllegroHammer and AllegroScrewdriver have a one-seed matched baseline and
combined-method screen (`T_`, `results/tools`). Unclaimed duplicate bar model
sweeps were removed to fund this broader task check.

`diagnose_model_rest.py` shows that the strongest mass/inertia relaxation
destabilizes the capsule at zero controls over the carry horizon: A moves
about 60 mm horizontally and drops 54 mm; B drifts only a few millimetres.
At realism 0.5 and 1 the same zero-control check stays close to rest.

The auxiliary-force PLF-V integration exposed an LPEC boundary mismatch:
LPEC obtains physical forces from the true-law judge, while the IP view had
additional restoration variables. The process-local patch now presents the
unaugmented physical transcription and force map to LPEC. Both the original
and structured LPEC matrix/linearization regressions pass in
`validate_lpec.log`. Affected crashed runs are excluded and rerun as XR2.

### Further controlled checks

A_GOAL/A_REACH/A_ALL add a deterministic model-level adequacy test to the
composed solver. They replay the *same* incumbent controls at successively
less relaxed levels and choose the first satisfying path/endpoint agreement.
This samples no controls and supplies no grasp. On stack seed 0, the coarse
model has normalized path error 36.7; sigma 0.001 still has error 0.294;
sigma 1e-6 has error 0.0061 and is accepted. All rejected levels and prefix
provenance are saved. Full-contact-curvature F_BASE/F_ALL checks on stack and
bar test whether dropping contact-equality curvature explains the failures.

A readout-only sign error was found in the optional `physical_dyn` diagnostic:
the auxiliary displacement must be subtracted from the augmented defect.
Version-1 JSON histories retain the original raw field for provenance; do
not use it. Version-2 runs identify the corrected diagnostic explicitly.
`collect_results.py` omits this field from older mechanism summaries. Contact
residuals, augmented dynamics residuals, true replay, optimization, continuation
acceptance and success counts are unaffected by this readout correction.

**Screen complete; outcomes are in [RESULTS.md](RESULTS.md).** No changes adopted as defaults.

Z_ADAPT additionally starts cold at zero controls, chooses a model by replay
adequacy, and admits a residual-feasible initial point before tightening the
endpoint. Failed correctors roll back to that accepted point. This distinguishes
continuation blocked by an infeasible first point from a branch that cannot
advance. It uses full contact curvature and is recorded in `results/admitted`.
All new code and comparison screens are frozen after this check; remaining
work is collecting and validating outcomes.

XL is a final direct PLF-V contact-reach comparison on both cube-lift and
stack seeds, cloned from XB with only GENERAL_REACH/GENERAL_CAP enabled.
The existing process-local hook is used; no new optimization algorithm or
cost modification is introduced. XL uses the same zero-start pipeline,
physical judge, budgets and saved-control readout as XB.

Z2_ADAPT additionally retains a predictor that passes all new-stage residual
and endpoint checks as an eligible corrector incumbent. The first Z prototype
admitted the initial point but only ranked iterates *after* the first IP chunk;
a bad corrector could therefore discard an already feasible new-stage predictor.
Z2 fixes that guard and is the complete feasible-branch-retention check. This
changes no objective or control initialization. Z and Z2 remain separate.

Residual interpretation: `eq` includes the virtual-control equalities. On
the closest-goal H_MODEL/H_REACH bar seed-0 iterates, its roughly 0.7 maximum
is the virtual-control magnitude, not a measured contact force error. New
readouts separate `constraint_force_eq`; legacy values must be interpreted
with the existing `auxiliary` field. This readout addition changes no solver
or continuation decision.

### Screen triage

After the direct restoration, six model-gated stack handoffs, all full-contact
curvature checks, and all feasible-start/predictor-retention checks completed
without new stack or Allegro solves, remaining cold lifted-IP repetitions and
superseded coarse handoffs were stopped. The standalone backend also fails the
known cube-lift control, making further repetitions of it a poor basis for a
production solve-rate claim. Exact run/job IDs and rationale are recorded in
`results/stopped_screen.json`; partial histories/incumbent references are in
`results/incomplete_snapshot.json`. Stopped configurations are excluded from
completed denominators. The matched direct PLF-V reach comparison completed
its existing budget; no production source/default is changed.

Final collection: 119 completed configuration runs, 43 explicitly stopped
screening configurations, and two earlier integration crashes fixed/rerun.
All 16 matched PLF-V outputs independently replay within 2.1e-11 and require
no actuator-bound clipping. No experiment batch allocation remains active.
See RESULTS.md for the paired outcomes and mechanistic findings.
