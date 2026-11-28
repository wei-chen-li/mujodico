# Handoff: mechanistic diagnostics of LMS + IP-PAS on the contact benchmarks

Date: 2026-11-14. Repo state: `master` at `f2fdc58` (IP-PAS with opt-in SAP warm start / float32 MJX), nothing committed from this work. Everything here is reproducible from `scripts/` (set `RESULTS_DIR` in the scripts to a writable folder) with the repo venv on the RTX 5070 Ti; `results/` holds the raw logs the numbers below are taken from, `figures/` the one figure.

Scope: why lifted multiple shooting (LMS) finds good contact solutions from uninformative initial guesses, why it fails on some square-knob, planar-fingers, and Allegro instances, and what that implies for the next formulation/solver. Baseline everywhere is `IppasLiftedMultipleShooting` with its current defaults (Gauss–Newton Hessian, smoothing scale 0.01, `mu_min=1e-2`, watchdog off, 150 iterations, state bounds off) unless stated. Success = terminal `state_cost < 0.01`, as in the paper.

## 1. Summary of findings

1. **Why lifting works (circle pushing).** Three phases: radial approach driven by the far-field tail of the smoothed contact law, migration around the object carrying a large *fictitious* lifted force (consistency residual ≫ 0, cost falling), then contact and feasibility restoration. Two ablations isolate the ingredients: without the far-field tail the solver never moves; without the gradient of the contact Jacobian J(q) inside the lifted integrator the pusher approaches but stays on the wrong side forever. Mechanism: the small far-field gradient sits in an *equality residual*, so Newton divides by it (large step in the right direction) instead of multiplying by it as a cost gradient would. The direction information comes from ∂(J(q)ᵀγ)/∂q, which scales with γ, not with the smoothing. Formal framework: lifted Newton (Albersmeyer & Diehl 2010).
2. **No-contact is B-stationary.** With φ > 0 and λ = 0 on every stage there are no biactive indices; the LPEC of an MPEC active-set method certifies the point. B-stationarity machinery can only help at biactive points (touching, zero force), which is the fingers' converged no-rotation grasp, not the circle no-contact case.
3. **Square knob failures are all solver aborts, and most are "ghost" solutions.** Of 40 seeds, 19 rotate the knob to the goal with the pusher never within 16 cm, using the velocity-amplified far field of the smoothed Hunt–Crossley law; 2 tunnel the pusher into the box. 9 ghosts pass the metric, so the physically valid rate is 21/40, not 30/40. Bounding the far field removes every ghost; exact Hessian removes restoration failures; both together recover 7 of the 10 failing seeds with real contact.
4. **Fingers-sphere (deterministic task) never converges with Gauss–Newton**, with dual infeasibility near 1e4 while both fingertips sit at the friction limit. Exact Hessian reaches feasibility but the goal stays at 0.02; with the far field bounded too it converges cleanly to a feasible grasp that does not rotate (goal 0.25): a genuine local minimum. IPOPT fails the same way (0.013, residual 0.5 after 500 iterations), so this is the formulation, not IP-PAS.
5. **Allegro (Table II ball): success requires reaching dynamic consistency, which Gauss–Newton achieves only for small goals.** 35–45% by the metric here (paper: 92%; no current setting reproduces that), only ~20% of seeds end consistent, and identical GPU runs flip success on 8/40 seeds. Successes converge to true KKT points by iteration ~50 with full steps; failures never reach feasibility, take half steps, and die in restoration. Exact Hessian reaches feasibility on 80–95% of seeds; with physics-initialized forces and 400 iterations, success rises to 55% and *consistent* success from 20% to 45%.
6. **Cross-cutting contract.** Lifting works when only *where the contact is* is relaxed and *what the force is* stays physical. Every failure breaks that: unphysical force at a distance (ghosts), missing curvature of the consistency rows (fingers, Allegro, knob restoration), steps through geometry (tunnels), soft cone/bound constraints (negative lifted forces transiently; slack-backed bounds in FATROP vs true bounds in IPOPT).

## 2. Circle pushing (PushSphere2d, seeds 0–2)

Iterate snapshots re-solve from the default init with the iteration cap k and log pusher geometry relative to the object plus lifted vs physical force (`scripts/diag_pushsphere.py`; figure `figures/lms_mechanism_seed0.png`).

| Phase | Iterates (seed 0) | Signature |
|---|---|---|
| A radial approach | 1–12 | gap 0.32 m → 0.004 m, alignment cos stays −0.99 (goal side) |
| B migration | 12–25 | pusher swings to the far side; lifted force 1.38 N·s vs physical 0.001 N·s |
| C contact + restore | 30–50 | contact closes, residual → 0, goal error 0.0009 |

Seeds 1 and 2 show the same phases (seed 2 migrates only at k ≈ 60–80). Ablations (`scripts/diag_ablate.py`):

| Ablation | Result |
|---|---|
| compact-support smoothing (no 1/φ tail; `reciprocal_approx_relu` → local relu) | frozen at no contact for 200 iterations, γ ≡ 0 |
| `stop_gradient` on J(q) in `_step_given_efc_force` | approaches (gap 0.003) but stays goal-side; pushes the wrong way forever |

Side observation: FATROP-style slack-backed bounds let the lifted normal go negative transiently (γ_min = −0.006 at k = 1).

## 3. Square knob (PushSquareKnobTable, 40 seeds)

Sweep: 30/40 pass the metric; all 10 failures have status `restoration_failed`; all successes stop at `max_iter` (the KKT tolerance is never reached). Classification of the iterate right before restoration starts (`scripts/knob_classify.py`, `results/knob_classify.jsonl`):

| Class | Seeds | Description |
|---|---|---|
| real contact | 21 | pusher on the box, consistent forces |
| ghost | 19 | goal reached with the pusher never within 16 cm; pusher speeds 1e4–6e5 m/s, positions to 1e4 m before breakdown; 9 counted as successes |
| tunnel | 2 | pusher inside the box after an early overshoot step (physical force 4847 N·s, 149 penetrating stages); 1 recovers |

Ghost mechanism: outside contact the smoothed law still evaluates the next-step prediction φ₀ + δt·vₙ and the (1/d − vₙ) factor (`hunt_crossley_normal_impulse` in `mjx/_src/solver_sap_util.py`), so approach velocity of the pusher or of the spinning knob surface yields real force at a distance; the knob needs only tiny torques (damping 0.05). Tunnel mechanism: Newton overshoot on the consistency row (the same step that makes the circle work) crosses a 0.02 m pusher through a face; inside, the closest-face normal is ambiguous and every trial step is rejected.

Variants on the 10 failing seeds (`results/knob_options.txt`, `results/knob_variants2.txt`, `results/classify2_*.log`):

| Variant | metric success | real-contact success | notes |
|---|---|---|---|
| default | 0/10 | 0 | |
| 400 iterations | 0/10 | 0 | ghost branch is an attractor |
| paper barrier (`mu_update_max_iter=1`) | 0/10 | 0 | |
| stock FATROP (`mu_min=0`, watchdog) | 2/10 | ? | |
| smoothing scale 0.001 (IPOPT's) | 6/10 | 4 | 5 ghosts remain |
| exact Lagrangian Hessian | 6/10 | 2 | no restoration failures; 4 ghosts |
| bounded far field (`farcap_patch.py`) | 5/10 | 5 | zero ghosts; remaining failures are late restoration aborts in contact |
| exact Hessian + bounded far field | 7/10 | 7 | near misses 0.025 / 0.03; one tunnel |
| IPOPT LMS (seeds 2, 6, 35, 0) | 4/4 | 4 | real contact, ordinary speeds |

"Bounded far field" = for φ₀ > 0 keep only the position tail ε·τ/φ with no velocity terms (`scripts/farcap_patch.py`). Under it circle pushing still succeeds 4/5. IPOPT is 3.11.9 in the venv; the repo wrapper demands ≥ 3.14 for iterate callbacks and `scripts/run_ipopt.py` bypasses that gate locally (callback becomes a no-op).

## 4. Fingers-sphere (FingersSphere2d; seed is unused, task is deterministic)

Contacts are pyramidal (4 facet forces each; an interim note claiming cone violation was an indexing error, all facets stay ≥ 0). Baseline: goal 0.033 (ball at 1.2 of 1.57 rad), primal infeasibility oscillating 0.2–4, dual 1e4, fingertip contacts at sliding ratios 0.8–0.95 of μ = 0.2, fingertip residuals 0.3–2.5 N·s never closing, plus a 44 N·s ghost force between the two fingers at 7.7 cm.

| Variant | goal error | state |
|---|---|---|
| base, 150 it | 0.033 | non-convergent |
| bounded far field | 0.166–0.386 | worse; the tail acts as scaffolding here |
| exact Hessian, 150 / 400 it | 0.022 / 0.020 | reaches feasibility (5e-11) then drifts |
| exact Hessian + bounded far field | 0.246 | converged (primal 5e-12, dual 0.2) to a feasible grasp that does not rotate |
| IPOPT LMS, 500 it | 0.013 | residual 0.53, same non-convergence |

## 5. Allegro ball (AllegroBallTable, 20 steps, ±30°, offsets ≤ 3 cm)

Setup facts: the initial state is a ball resting on the palm (1.1 mm palm penetration, no fingertip contact; it drifts 16 mm when simulated), the interpolation guess is force-free, so the first 3–5 iterates fling the ball (quaternion error ≈ 1, joint speeds 10–18 rad/s) in every seed. Converged grasps squeeze at 14–27 N·s per step, about 100× the ball's weight (0.26 N·s). The success threshold is dominated by the 100× position weight: it means roughly "ball within 1 cm of the goal position"; rotation barely counts.

Sweeps (`results/sweep_allegro_*.jsonl`): default 35% (17 restoration failures, rest near misses 0.01–0.06); rerun of the same thing 40%; paper barrier setting 18%; plain quaternion cost 35%; 400 iterations 32% (28 restoration failures). 60-step 180° variant: 0/8.

Success vs failure (`results/diag_allegro*.log`, `scripts/analyze_allegro.py`):

| | successes (39, 16, 24) | failures (1, 11, 34, 29, 0) |
|---|---|---|
| final primal infeasibility | 1e-10 to 1e-14 | 0.3 to 30 |
| consistency residual | 0 | 0.1 to 33 N·s |
| median step length | 0.8–1.0 | 0.4–0.5 |
| restoration | none / brief, late | enters at 55–80, never recovers |
| converged by | iteration 50–60 | never |
| goal offset, rotation | 0.2–1.2 cm, 0–12° | 1.6–3.7 cm, 9–29° |

Across 40 seeds success tracks translation (offset < 1.5 cm: 78%; > 3 cm: 0%), not rotation (all bins ≈ 35%). Identical runs flip success on seeds 2, 4, 10, 15, 17, 18, 20, 21 (GPU reductions are not deterministic; the iteration is chaotic).

Variants on seeds 0–19 (`results/allegro_*.log`):

| Variant | success | success and consistent (resid < 0.05) | reached feasibility |
|---|---|---|---|
| default | 45% | 20% | 15% |
| forces initialized from physics | 35% | 20% | 10% |
| exact Hessian, 150 it | 15% | 5% | 80% |
| exact Hessian + force init, 150 it | 20% | 10% | 90% |
| exact Hessian + force init, 400 it | 55% | 45% | 95% |

Many exact-Hessian runs end with status `restoration_failed` while already holding a consistent on-goal iterate (residual 1e-8); the status is misleading, the iterate is fine.

## 6. Proposal

**Formulation**
- Keep LMS: hard dynamics and cone, consistency γ = f_contact(x,u) as the only relaxed object. Smoothing is the MPCC relaxation parameter; treat it as such.
- Parametrize lifted forces inside the cone (normal as a true bound, tangential as μ·γₙ·b/√(1+|b|²); pyramids as facet weights). Removes the degenerate squared-cone row and the soft slack-backed bounds; the most plausible remaining difference from IPOPT.
- Contact choice as an outer loop over IP-PAS (LPEC/branch step on biactive contacts), targeting the fingers no-rotation minimum. Not as a replacement inner solver.
- Initialize forces, not states: physics along the initial guess (done), then an object-only impulse solve.

**Contact dynamics**
- Velocity-free, bounded far field outside contact, scheduled like a barrier parameter (strong early, removed in a final polish). Removed all knob ghosts, kept the circle mechanism, but the fingers need the scaffolding early, so schedule rather than delete.
- Friction regularization stays; the solver needs its curvature.

**Solver (IP-PAS)**
- Lagrangian curvature for the consistency rows (exact, or active contacts only, or quasi-Newton on the multiplier-weighted term). Most effective single change on three of four tasks.
- Geometry-aware step guard: reject trial steps that carry a gap from > 0 to below a margin in one step.
- Acceptance rule that stops at a consistent iterate under the goal tolerance (nearly all successes end in `max_iter` or a spurious late restoration failure).
- Smoothing continuation tied to μ (IP-PAS and IPOPT currently differ 10× by accident).
- Benchmark validity: count success only with contact stages, bounded speeds, and residual below tolerance; run Allegro seeds twice or with deterministic reductions.

**Order**
1. Exact/contact-row Hessian + acceptance rule on all four tasks with the validity metric (baseline for everything else).
2. Bounded, scheduled far field; confirm the circle still migrates and the knob stays ghost-free.
3. Cone-interior parametrization with true bounds; compare with IPOPT on the knob seeds.
4. Force initialization from an object-only impulse solve; biactive branch step on the fingers.
5. Only then MPCC machinery, as the active-set outer loop.

## 7. Open questions

- Why does IPOPT solve the ghost-prone knob seeds? Smoothing scale and Hessian mode were ruled out; true bounds and globalization remain.
- What reproduces the paper's Allegro 92%? Neither the frozen-barrier setting, the plain cost, nor 400 iterations does with the current solver; the paper runs used `FatropReferenceJAX` and may have differed in hand model and tolerance.
- Is the 100× squeeze in Allegro a cost-design issue (position servos, R = 0.01) that makes the consistency rows needlessly stiff?
- How much of the Allegro chaos is the δt = 0.05 next-step prediction (fingertips "touch" 1–2.5 cm early at ordinary speeds)?

## 8. Files

`scripts/`: `diag_pushsphere.py` (circle iterate snapshots), `diag_ablate.py` (tail / J-gradient ablations), `plot_mechanism.py` (figure), `diag_task.py` (generic iterate + trace snapshots for any task), `analyze_knob.py`, `analyze_allegro.py`, `knob_classify.py`, `knob_classify2.py` (classification under variants; takes options JSON and optional `farcap`), `knob_variants2.py`, `knob_options.py`, `farcap_patch.py` (bounded far field, import to patch), `fingers_cone.py` (fingers variants; the elliptic `squash` mode asserts on pyramidal contacts), `allegro_variants.py` (determinism / force init / exact Hessian), `run_ipopt.py` (IPOPT cross-check with the version gate bypassed).

Run from the repo root with the venv and `XLA_PYTHON_CLIENT_PREALLOCATE=false` if several GPU jobs overlap (JAX preallocates 75% of the GPU per process otherwise).


**Thesis.** Across the four tasks, one principle explains both the wins and the losses: lifting works because it lets the solver temporarily violate *where the contact is* while keeping *what the force is* physical, and the solver then closes that gap by Newton on the consistency rows. Every failure we found is a place where that contract is broken: the far field lets unphysical force exist at a distance (knob ghosts, finger-to-finger ghosts), the Newton model lacks the curvature of those rows (fingers, Allegro, knob restoration), the step overshoots through geometry (knob tunnels), or the cone and bound constraints are soft (negative lifted forces on the circle, slack-backed bounds). So the direction is not a different outer formulation; it is to make the consistency gap the *only* thing that is ever relaxed, and to give the solver the curvature and guards to close it.

## Formulation

- **Keep LMS as the backbone**: hard dynamics x⁺ = f_integrate(x,u,γ), hard cone, and the constitutive consistency γ = f_contact(x,u) as the single relaxed object. This is already a KKT-reduced MPCC with the smoothing parameter playing the role of the relaxation parameter, which is why the circle mechanism needs the tail but not its magnitude.
- **Make force feasibility structural, not constrained.** Parametrize each lifted force inside its cone (normal ≥ 0 as a true bound; tangential as μ·γₙ·b/√(1+|b|²) or, for pyramids, facet weights that sum to one). This removes the squared-cone row that is degenerate at γ = 0, removes the slack-backed inequality that let the circle solver run negative forces transiently, and is the most plausible remaining difference from IPOPT, which solved the ghost knob seeds with true bounds.
- **Treat contact choice as an outer loop, not an inner solver.** The only genuine local minimum we observed was the fingers grasp that holds without rotating, after the solver converged. That is the biactive case where an LPEC or branch step over touching-but-inactive contacts earns its keep. The no-contact circle case is B-stationary and needs long-range signal instead, which the tail provides.
- **Initialize forces, not states.** Seeding γ from physics on the initial trajectory helped the Allegro task only in combination with curvature (55% at 400 iterations versus 20% consistent baseline); seeding from an object-only solve of the required impulses is the next version to try, because it triggers the migration phase directly.

## Contact dynamics

- **Separate the far field from the physics.** Outside contact use a velocity-free, monotone position tail (the knob ghosts came entirely from the next-step prediction φ₀ + δt·vₙ and the (1/d − vₙ) factor), schedule its strength like a barrier parameter, and polish with it removed. The bounded tail removed all 19 knob ghosts without breaking the circle approach.
- **Decide what the tail is for.** On the fingers it acts as scaffolding during iterations and removing it drops the solver into the no-rotation minimum. So the schedule matters: strong early, then off, with the active-set loop taking over once contacts are biactive.
- **Keep friction regularization but give the solver its curvature.** The fingers run at sliding ratios of 0.8 to 0.95, the Allegro grasps squeeze at 100× the ball's weight, and in both the Gauss–Newton model is what fails. The contact law is fine; the solver's model of it is not.

## Solver

- **Constraint curvature in the KKT system**, at least for the consistency rows of active contacts. This was the single most effective change on three of four tasks: it ended restoration failures on the knob, cut the fingers' dual infeasibility 1000×, and took Allegro feasibility from 15% to 95% of seeds.
- **Step guards tied to geometry**: reject or cap steps that carry a gap from positive to below a margin in one step. One tunnel in ten survived everything else.
- **A stopping rule for consistent, on-goal iterates.** Nearly every success ends in "max iterations" or a spurious late "restoration failed" while already holding a feasible solution.
- **Smoothing continuation inside the IPM**, tied to μ, replacing the fixed scale. IP-PAS and IPOPT currently differ 10× here by accident.
- **Benchmark hygiene**: count a success only with contact stages, bounded speeds, and residual below tolerance, and run Allegro seeds twice or with deterministic reductions; 8 of 40 flip today.
- **Where the GPU pays off**: batches of seeds, force initializations, and branch choices in one compiled solve. That is the natural home for the combinatorial outer loop.

## Order I would run it in

1. Exact or contact-row Hessian plus the acceptance rule, on all four tasks with the physical-validity metric. This is the baseline everything else is measured against.
2. Bounded, scheduled far field. Check the circle still migrates and the knob stays ghost-free.
3. Cone-interior parametrization with true bounds; compare against IPOPT on the knob seeds to confirm that is the remaining gap.
4. Force initialization from an object-only impulse solve, then the biactive branch step on the fingers no-rotation minimum.
5. Only then revisit MPCC machinery, and only as the active-set outer loop over this inner solver.

The experiments above are all runnable with the scripts already in the scratchpad; the first two are a day's work and would tell you whether the Allegro and knob numbers move together, which is the real test of the thesis.