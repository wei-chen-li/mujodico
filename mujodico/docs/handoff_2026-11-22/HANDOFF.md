# Handoff: a one-shot LMS + IP-PAS reformulation that regrasps — plan, hypotheses, experiments

Date: 2026-11-22. Repo state: `master` at `f2fdc58` plus the uncommitted opt-ins described in `../handoff_2026-11-14/followup/PRINCIPLES.md`.

**Status (end of 2026-11-22): the plan below was executed; results are in §10, read that first.** Sections 0–9 are the plan as written before any experiment and are left unchanged, so the hypotheses can be checked against what was found. In short:
- Component A (relocation) failed at E1 and was stopped.
- Component C became **recipe R**: restarted 20-iteration IP-PAS bursts, accepted only on the true law. One shot, it solves fingers-hard 24/24 (six runs) in 6 s median per seed, 3× faster than WVCP S2 on the same GPU.
- Knob needs a TVLQR projection on top of R: 15/20 with smoothing up to 10 (variant R10), and 18/20 with a wide-smoothing discovery.
- B2 is correct and cheaper per iteration but needs more iterations; B1 cannot discover contact.
- No package source was modified: all new code is in `scripts/`.

Read first, in this order: `../handoff_2026-11-14/HANDOFF.md` (why lifting works), `../handoff_2026-11-14/followup/PRINCIPLES.md` §1–§4 (current recipe and principles P1–P8), and the header of `../handoff_2026-11-14/followup/scripts/priced_lms.py` (the priced-ghost method this plan starts from).

## 0. What is being asked, and the short version of the plan

**Goal.** A single formulation and solver, built on lifted multiple shooting (LMS) with IP-PAS, that:

1. finds regrasps (make → break → make sequences) without windows;
2. needs no informed initial guess, no multiple starts, no seeds, no random sampling: one solve from the held initial state with zero controls;
3. is fast, and avoids enumerating contact sequences (enumerating a list the size of fingers × time steps is acceptable);
4. does not lean on heavy smoothing: the returned plan must be a trajectory of the unsmoothed contact law.

**Three proposed components**, independent enough to test separately:

| | Component | What it replaces | Main risk |
|---|---|---|---|
| A | **Priced relocation**: a per-step kinematic jump of the actuated joints, priced, then priced out | Priced ghost forces; multiple starts for regrasp | Pricing the jump out may fail the way pricing the ghost out failed |
| B | **Explicit consistency**: evaluate the contact law at the lifted trajectory's own next velocity, with no nested contact solve (two variants, §4.B) | The SAP solve inside the consistency equality; in one variant the lifted forces and their barrier | The pure variant probably loses the term that steers the hand around the object (§4.B) |
| C | **True-law acceptance**: the unsmoothed rollout decides what the solver keeps | Smoothing walk-down phases, "best phase" bookkeeping, restoration | Open-loop sensitivity on knob-type tasks |

**Order of work** (details in §5; each step has a pass/fail rule and a fallback in §6):

1. E0: reproduce baselines and save stalled plans. Also run the cheap decomposition baseline (E0c) that any new method must beat.
2. E1: is a relocation worth anything at a stalled plan? If no, stop work on A and go to fallback F1.
3. E2: full relocation pipeline on fingers-hard, with regressions.
4. E3: component B unit tests and the steering test.
5. E4: component C on knob and fingers-hard.
6. E5–E6: combination and wider tasks.

If only one day is available: E0, E0c and E1. They decide whether component A is worth building.

## 1. Evidence this plan is built on

All numbers are from `../handoff_2026-11-14/followup/results/pricing_2026-11-21/`. Success is always: terminal state cost < 0.01 when the plan's controls are executed open-loop under the unsmoothed law from x0 ("true law").

**1.1 Priced ghost forces: relaxing works, removing the relaxation does not.** Rows `ippas/priced_lms_P2.jsonl`; reproduce with `python scripts/stage_stats.py`.

| Task (seeds) | Stage A: ghost-assisted rollout reaches goal | Stage B: ghost < 0.1% of force with goal held | True-law success | Phases ending at the iteration cap |
|---|---|---|---|---|
| PushSphere2d (10) | 10 | 10 | 10 | 65/65 |
| FingersSphere2dRandomized (24) | 24 | 24 | 22 | 159/163 |
| FingersSphere2dRandomizedHardLong (24), "fingers-hard" | 24 | **2** | 7 | 313/321 |
| PushSquareKnobTable (20), "knob" | 19 | 12 | 6 | 285/288 |

- Fingers-hard seed 0, stage B: as the price rises 10⁴×, the ghost share of the force goes 15% → 0.02% → 24% → 18% while the goal error grows from 0.004 to 0.10. The goal-hold penalty and the price trade against each other. There is no ghost-free plan near the relaxed plan.
- Baselines on the same fingers-hard seeds, one start: μ₀ = 1e-3 gives 6/24, μ₀ = 0.1 gives 0/24 (`t1.jsonl`, labels `B001`, `B01`). With five starts (M5) 15/24; with windows (WVCP S2) 21–23/24.

**1.2 The relaxed plan is a single stroke.** Three saved stage-A plans of the rigid IPOPT prototype (`plans/pw5D_FingersSphere2dRandomizedHardLong_{0,1,2}.npz`); reproduce with `python scripts/ghost_where.py` (CPU, ~1 min).

| Seed | Goal rotation | Plan rotation | Rotation done by step | Make/break events per fingertip | Force across a gap > 5 mm | Steps with a joint within 3° of its range |
|---|---|---|---|---|---|---|
| 0 | −98° | −87° | −80° by step 50 of 200 | 1 make, 1 break | 0% | 0 |
| 1 | +91° | +85° | +75° by step 25 | 1 make, 1 break | 30%, all in steps 0–25 | 0 |
| 2 | −76° | −66° | −57° by step 25 | 1 make, 1 break | 17%, all in steps 0–25 | 0 |

- The ghost was spent on turning the ball before the fingertips arrive. It bought time, not a second stroke.
- About 150 of 200 steps are idle after the stroke. Time is available; the second stroke is simply never found.
- Caveat: these are plans of the rigid prototype (`scripts/pw.py` in the pricing folder), three seeds. The IP-PAS runs saved no plans. E0 fixes that.

**1.3 The smoothed model's own rollout is a poor judge on knob.** Of 23 ghost-free phases at planning smoothing whose own smoothed rollout reaches the goal, 3 reach it under the true law (fingers: 39 of 46). Later smoothing phases often undo earlier hits (the "best phase" finding of 2026-11-21).

**1.4 Earlier findings this plan relies on** (see the 2026-11-14 handoff and PRINCIPLES.md):

- Lifting escapes no-contact through two terms: the far-field tail of the smoothed law inside an *equality* (Newton divides by its small gradient), and ∂(J(q)ᵀγ)/∂q with the *lifted* γ, which carries the direction information. With `stop_gradient` on J(q) the pusher approaches but never goes around the object.
- The log barrier on the lifted forces acts as a contact attraction whose strength is μ: knob needs μ₀ = 0.1, fingers needs 1e-3, and tying smoothing to μ did not unify them (Test 1, 2026-11-21). **Do not re-propose tying ε to μ, or product-priced optional forces.**
- An interior-point iterate can "reach the goal" through whichever constraint is unconverged. The fix that worked: restart every phase from, and judge on, the rollout that includes the relaxation variables.
- LMS dynamics apply contact forces only, so plans can lean on joint limits unless joint ranges are hard state bounds.

## 2. Diagnosis (interpretation, not yet tested)

**D1. A relaxation is only useful if the thing it relaxes has a physical substitute that can replace it continuously.** A ghost force can be replaced by a real contact force only where the finger already is. For a second stroke the finger is not there, so raising the price cannot move the plan to an exact one; it can only trade goal error for ghost. The far-field tail has the same limit: it handles approach, where the gap closes monotonically, but a regrasp needs the finger to move *away* first, so the consistency residual has to rise before it falls.

**D2. A regrasp is probably not visible to first order from a stalled stroke.** Release and return are cost-neutral, and the gain appears only after re-contact. That would explain why more iterations do not help while independent draws do, and why outcomes are chaotic in rounding.

**D3. Finger relocation has a perfect substitute: real finger motion.** A jump of a joint by Δ and a real motion of that joint by Δ are kinematically identical. They differ only in what they cost (time, and friction if the finger is loaded). So a priced jump can be exchanged for real motion gradually, provided idle time exists. §1.2 says it does.

D1–D3 are the reasoning behind component A. E1 tests D2 and D3 directly before anything large is built.

## 3. Hypotheses

Each has a prediction that can fail.

| | Hypothesis | Prediction | Falsified if | Tested in |
|---|---|---|---|---|
| H1 | At a stalled fingers-hard plan, a relocation of the actuated joints has a large first-order value | Cost gradient w.r.t. a jump is ≥ 10× larger on stalled plans than on solved plans, concentrated after the stroke ends, pointing against the stroke direction | Gradient is within 2× of the solved-plan level, **and** a zero-price relaxed solve with jumps does not reach the goal | E1 |
| H2 | With jumps allowed, the solver finds goal-reaching plans whose jumps are sparse in time | ≥ 20/24 fingers-hard seeds reach the goal on the jump-inclusive rollout; ≥ 80% of jump travel lies in ≤ 3 clusters per finger | < 15/24, or jump travel smeared over the horizon | E1b, E2 |
| H3 | Jumps can be priced out without losing the goal, because real motion substitutes for them | Stage-B clean exit on ≥ 15/24 fingers-hard seeds (ghost pricing: 2/24); true-law success ≥ 15/24 in two runs | Clean exits ≤ 6/24 (no better than ghost pricing within noise) | E2 |
| H4 | The contact law can be evaluated explicitly at the lifted next velocity with the same solutions and lower cost per iteration | Residual of the explicit form at SAP solutions < 1e-6; linearization time down ≥ 30% on fingers; success unchanged within noise | Success drops by > 3 seeds on any task in two runs, or no time gain | E3 |
| H5 | Removing the lifted forces (pure velocity lifting) removes the μ₀ dependence but also removes steering | One μ₀ serves knob and fingers; **but** the pusher fails to go around the object on PushSphere2d | (either half can fail independently; see E3b) | E3b, E3c |
| H6 | Using the true-law rollout as the acceptance test recovers plans the smoothed judgment loses | Knob open-loop one-shot from 2/20 to ≥ 10/20; fingers-hard never worse than the final-phase result | Knob stays ≤ 5/20 | E4 |

## 4. Methods

Conventions used below. State x = (q, v, act). Step h = `model.opt.timestep`. LMS stage variables w = (u, cf): controls and lifted contact forces. Stage equality ("consistency"): cf − Φ_ε(x, u) = 0, where Φ_ε is the MJX contact solve at smoothing ε. All new formulations go in **standalone files** next to `priced_lms.py`, as that file does. Editing package source invalidates the IP-PAS export cache (`~/.cache/mujodico_ippas/export`), so the first run per horizon then pays a cold compile.

### 4.A Priced relocation

**Formulation.** Add to each stage a jump r_t ∈ ℝ^{n_a} on the actuated joint positions (n_a = 4 on fingers).

```
w_t = (u_t, cf_t, r_t)
x_{t+1} = f(x_t, u_t, cf_t)  with  q_a,{t+1} += r_t        # velocities untouched
cf_t    = Φ_ε(x_t, u_t)                                     # unchanged LMS consistency
bounds:   cf ≥ 0 / cone, u bounds, joint ranges and |v| ≤ 5 as state bounds, |r_t| ≤ r_cap
cost   += ρ Σ_j |r_t,j|_δ (κ₀ + N_t,j / f_ref) + reg ‖r_t‖²
```

- Because the jump does not enter the velocity, the contact law sees no slip from it. A jump along the object surface is a frictionless slide of the contact point; a jump away from the surface is a lift.
- |·|_δ = sqrt(·² + δ²) − δ with δ = 1e-3 rad: an L1-type price, so jumps concentrate in few steps.
- N_t,j is the sum of the lifted normal forces of the contact pairs that joint j moves (structural: the pair's body is a descendant of joint j's body in `m.body_parentid`; computed once at construction). It is read from cf_t, which is in the same w_t, so the price is a function of w only. Purpose: a first-order incentive to unload a finger before relocating it, so that real backward motion (which would drag the object if loaded) becomes a free substitute.
- f_ref: the mean nonzero normal force of the plan at the end of the discovery phase. κ₀ = 0.1 as in `priced_lms.py`. Both are swept in E2.
- r_cap = c · v_max · h with c = 10 (v_max from `ctrlrange` for velocity servos; for other actuators use `velocity_bound`). The cap prevents teleporting through geometry and is a second way to remove jumps (shrink c to 0). It is passed as a runtime value through `IpPasSolver(ineq_param=...)`, so changing it needs no recompile.
- Joint ranges stay hard state bounds (`state_bounds=True` in `priced_lms.py`), and they apply to the post-jump state.

**Why this should be first-order visible (the argument E1 tests).** In the NLP with r fixed at 0, the sensitivity of the optimal cost to r_t is the dynamics multiplier on the actuated joint positions at t+1 (envelope theorem; the controls re-optimize at second order only). At a stall with a joint against its range, that multiplier accumulates the bound multipliers of all later steps, so it is not zero. For a stall by roll-off rather than a joint limit (which is what §1.2 shows in the prototype plans) the multiplier comes through the consistency rows; whether it is large is an empirical question.

**Schedule** (deterministic, one start; mirrors `PricedLMS.solve`).

1. **Discovery, jumps off** (r_cap = 0): the existing one-start recipe, phases D and P of the archived M5 recipe at the end of PRINCIPLES.md, with μ₀ = 1e-3, `hess=[1,0,0]`, `far_field_margin=0.01`, `velocity_bound=5`, `match_lookahead=True`.
2. **Verify.** Roll the controls out under the true law. If the goal is reached, return. Relocation is only invoked on a verified miss.
3. **Scale.** ρ_crit = max over (t, j) of |∂J/∂r_t,j| / (κ₀ + N_t,j / f_ref), from one reverse-mode pass through the jump-inclusive rollout at r = 0 (same idea as `crit` in `priced_lms.py`, but the gradient must go *through the law*, not with frozen forces: a jump pays through the contact it enables later). If ρ_crit is below a floor (no jump pays), report "no relocation pays" and return the incumbent.
4. **Stage A.** Enable jumps (r_cap on). Lower ρ from ρ_crit by ×0.5 per phase until the jump-inclusive rollout reaches the goal (tolerance 0.005), at most 12 phases.
5. **Stage B.** Hold the goal (one-sided terminal penalty, as `hold_w` in `priced_lms.py`), raise ρ by ×√10 per phase until jump share < 1e-3, at most 8 phases. Jump share = Σ|r| / (Σ|r| + Σ|real actuated travel|).
6. **Stage C.** Jumps pinned to zero (r_cap = 0), smoothing walked down ×1, ×0.1, ×0.01, ×0.001; return the best phase under the true law (not the last).

Every phase starts from, and is judged on, the rollout of its controls **and jumps** under the law (`rolled()` in `priced_lms.py`). Later phases start the barrier at 1e-3 (P4).

**Implementation steps.**

1. Copy `followup/scripts/priced_lms.py` to `scripts/reloc_lms.py` here. Remove the ghost machinery (`_condim3_copy`, `geom`, `ghost_qfrc`, `prices`). nw = nu + ncf + n_a.
2. `dynamics(x, w)`: call the existing force-given step, then `xn.at[qa_idx].add(r)`. `stage_equality`: `cf - law(x, u)` as in LMS.
3. `stage_cost`: add the price. `stage_inequality(x, w, r_cap)`: append `r_cap - r` and `r_cap + r`.
4. `crit`: `jax.grad` of the rollout cost w.r.t. r through `law` (the SAP solve has a `custom_jvp` in `mjx/_src/solver_sap.py`; check that reverse mode through it works on a 10-step rollout before the full horizon. If it does not, use `jax.jacfwd` over a (t, j) subset or forward-mode per joint: n_a × N directions, batched).
5. `roll(x0, us, rs, sm)`: scan of `law` + `dynamics` with jumps.
6. Runner: add `METHOD=reloc` to `followup/scripts/pl_run.py` (it already records plan goal, true-law goal, TVLQR goal, per-phase history). Save plans with `SAVE_DIR`, including r.
7. Unit checks before any benchmark: (a) with r_cap = 0 the solve reproduces `IppasLiftedMultipleShooting` with the same settings to solver tolerance; (b) a hand-set single jump moves only the intended joint and leaves velocities unchanged; (c) the true-law rollout of a plan with all r = 0 equals `truem.rollout`.

### 4.B Explicit consistency (two variants)

**Observation.** In `mjx/_src/solver_sap.py` every constraint impulse is an explicit function of the constraint-space next velocity: `sap_constraint.calc_impulse(vc)` with `vc = Jc @ qvel`. The solve finds the next velocity v⁺ at which `_calc_cost_gradient` vanishes:

```
g(v⁺; x, u) = qM v⁺ − qM_qvel_smooth − Σ_c J_cᵀ γ_c(J_c v⁺; q, ε) = 0
```

with `qM`, `qM_qvel_smooth` from `Context._linearize_unconstrained_dynamics` (mass matrix, implicit-integrator correction, smooth forces including actuation). The rows c cover contacts, joint and tendon limits, dry friction and equality constraints.

A multiple-shooting trajectory already carries a candidate v⁺ (the next node's velocity). So the nested solve can be replaced by explicit evaluations, and the NLP's own Newton iteration does the contact solve.

**Variant B2, "explicit-consistency LMS" (recommended first; keeps the lifted forces).**

```
w_t = (u_t, cf_t)                       # cf may also include the joint-limit rows
x_{t+1} = f(x_t, u_t, cf_t)             # unchanged LMS dynamics
0 = cf_t − γ(J(q_t) v⁺(x_t, u_t, cf_t); q_t, ε)     # v⁺ = velocity part of f(x_t, u_t, cf_t)
```

- At a solution this is exactly the SAP fixed point, so plans are trajectories of the same law.
- The lifted cf still multiplies J(q)ᵀ in the dynamics, so the steering term of §1.4 is kept.
- Lifting the limit rows as well (4 extra variables on fingers) makes the planning dynamics the full law, which removes the need for joint ranges as hard state bounds.
- Cost: the equality's Jacobian w.r.t. cf is no longer the identity (it is I + G·W with G the impulse gradient and W a Delassus-type matrix), so `eq_identity_cols` (optional in `IpPasSolver`) cannot be passed and the contact-condensation shortcut in the PAS backend is lost. Measure whether dropping the SAP solve and its implicit derivative outweighs that.
- The force barrier, and with it the μ₀ dependence, stays. B2 is an efficiency and correctness change, not a fix for the μ₀ problem.

**Variant B1, "velocity lifting" (no force variables).**

```
w_t = (u_t, v̄_t)
x_{t+1} = (q_t ⊕ h v̄_t, v̄_t, act⁺)     # mjx forward._advance with qacc = (v̄ − v)/h
0 = g(v̄_t; x_t, u_t)                   # nv equations, all constraint rows, full law
```

- No lifted forces, so no force bounds, no cone inequalities and no barrier on them. nv lifted variables per stage instead of ncf (7 vs 32 on fingers; the book model has 286 lifted forces and runs out of GPU memory at long horizons).
- **Expected problem.** Without a lifted force, the only force in J(q)ᵀγ is the law's own, which is near zero away from contact. The term ∂(J(q)ᵀγ)/∂q that tells the solver which side to push from then vanishes. By the 2026-11-14 ablation this should reproduce "approaches but stays on the wrong side". B1 is included because it is the clean test of whether the force barrier is what makes μ₀ pick the contact mode (H5), not because it is expected to win.

**Implementation steps.**

1. `scripts/explicit_lms.py`, standalone. Build `d` as `mjx.forward` does up to `fwd_acceleration`, then `ctx = solver_sap.Context.create(m, d)`.
2. B2 equality: compute v⁺ from the force-given step (`_step_given_efc_force` in `trajopt/_src/transcriptions.py`), then `_calc_constraint_impulse(ctx.replace(qvel=v_plus)) / h` on the lifted rows, minus cf.
3. B1 equality: `_calc_cost_gradient(ctx.replace(qvel=v_bar))`; dynamics through `forward._advance`.
4. Scale the B1 equality rows (they are momentum residuals; divide by h and by a mass scale) so that the primal-infeasibility tolerance means the same as in LMS.
5. Unit checks (E3a) before any benchmark.

### 4.C True-law acceptance

**Principle.** Smoothing may shape the *step*, never the *judgment*. `shooting_transcription` in `trajopt/_src/transcriptions.py` already does this for single shooting (value from the unsmoothed step, derivative from the smoothed one). C extends it to LMS at the level of the outer loop.

**C1, wrapper level (no package edits; do this first).**

```
incumbent = true-law rollout of the discovery plan (controls and jumps)
repeat until budget or no progress:
    run IP-PAS for k iterations (k = 20) at the current smoothing, starting from the incumbent
        (x = rollout states, cf = law forces on the rollout, barrier restarted at 1e-3)
    candidate = true-law rollout of the new controls and jumps
    merit = true-law cost of candidate + prices
    if merit < incumbent merit:  accept; try the next lower smoothing for the next burst
    else:                        reject; keep the incumbent; stay at (or go back up to) the last smoothing that produced an accepted burst, halve k
return incumbent        # always an exact true-law trajectory
```

- The returned plan is a true-law trajectory by construction, so "plan vs replay" disagreement cannot occur.
- The smoothing level is chosen by accept/reject instead of a fixed ladder. Record the largest smoothing multiplier ever used.
- C1 starts only after the discovery phase. During discovery the unpriced consistency violation *is* the mechanism (§1.4), and projecting onto rollouts would destroy it.
- A rollout costs 20–50 ms per 100 steps (PRINCIPLES.md §5), against roughly 0.4 s per 20-iteration burst.
- Build it on `IppasLiftedMultipleShooting` (`rollout(x0, us, 0.0)` is the true-law rollout; `solve` accepts a trajectory init and per-phase settings) or on `reloc_lms.py` once A exists.

**C2, solver level (only if C1 shows a gain; package edit).** Replace the filter's restoration phase in `trajopt/_src/fatrop_ref/ippas.py` (`_enter_resto_or_fail`) by "reset the iterate to the smoothed-law rollout of its controls, clear the filter, continue". `restoration_failed` is the most common abort status in the logs, and the rollout is an exactly feasible point that costs one scan.

## 5. Experiments

**Common protocol.**

- Tasks and seeds: fingers-hard = `FingersSphere2dRandomizedHardLong` 0:24; fingers = `FingersSphere2dRandomized` 0:24; knob = `PushSquareKnobTable` 0:20; `PushSphere2d` 0:10. Harder tasks are registered by importing `followup/scripts/hard_tasks.py`.
- Initial guess: x0 held, zero controls, zero forces (`INIT=hold` in `xp.py`; the default in `pl_run.py`). One start. No noise.
- Metric: `true_ok` (true-law open-loop cost < 0.01). Also record plan goal, TVLQR goal, iterations, wall time, statuses, largest smoothing multiplier used, and for A the jump share per phase.
- Noise: identical GPU runs flip up to ±3 of 24 fingers-hard seeds. Run every arm **twice** and report both counts. For seed-by-seed comparisons use `XLA_FLAGS="--xla_gpu_deterministic_ops=true --xla_gpu_enable_triton_gemm=false"` (about 1.8× slower).
- Timing: one job on the GPU at a time. Report warm-cache times, and say when a run included a cold compile.
- Always save plans (`SAVE_DIR`). Results go to `results/` here as JSONL, one row per (task, label, seed), same schema as `pl_run.py` rows.

### E0. Baselines and stalled plans (half a day)

- **E0a.** Re-run the one-start baseline on fingers-hard with plans saved: label `B001` from `pricing_2026-11-21/scripts/mkspec.py` through `scripts/lane.sh` with `SAVE_DIR` set. Expect 6 ± 3 of 24. Also `B01` and `B001` on knob 0:20 and fingers 0:24 (open-loop on 2026-11-21: knob 2/20 for both, fingers 9/24 and 23/24).
- **E0b.** For every failing fingers-hard seed, build the **stalled plan**: the true-law rollout of the returned controls. Classify the stall with a variant of `scripts/ghost_where.py`: number of make/break events per fingertip, step at which rotation stops, whether a joint is within 3° of its range, idle steps after the stall. This replaces the three-plan evidence of §1.2 with all seeds from the actual solver. If most stalls are multi-stroke attempts that fail for other reasons, revisit §2 before going on.
- **E0c. Stall-triggered continuation (the baseline to beat).** On a verified miss, find the stall step t_s (first step after which the object coordinate advances by less than 1% of the remaining error over 10 steps), commit the true-law rollout up to t_s, and re-solve the remaining horizon from that true state with the same one-start recipe and held init. Repeat up to 3 times. This is a WVCP window placed at the stall instead of on a fixed 1 s grid, with no lookahead doubling and no joint margin. It costs one extra solve per stroke.
  - Why it is here: it needs no new formulation, and it tells how much of the regrasp problem is solved simply by restarting discovery from the stalled state. Component A has to beat it on success or on time to justify its complexity.
  - Implementation: about 60 lines around `IppasLiftedMultipleShooting`, reusing the task-update and rollout calls in `followup/scripts/wvcp.py`.

### E1. Is relocation worth anything at a stall? (half a day; decides component A)

- **E1a, gradient.** On each stalled plan from E0b and on each solved plan (control group), compute G[t, j] = ∂J/∂r_t,j at r = 0 with the controls fixed, through the jump-inclusive rollout under the smoothed law at multipliers 1 and 0.1.
  - Statistic: V = max over (t, j) of |G| · v_max · h, i.e. the cost change per step-equivalent of jump. Also where the maximum sits in time relative to the stall, and its sign relative to the stroke direction.
  - Supports H1: median V on stalled plans ≥ 10× median V on solved plans, maximum located after the stall, sign against the stroke.
  - A weak result here is not final: with fixed controls a jump may only pay together with a control change. E1b is the decisive half.
- **E1b, relaxed solve at zero price.** From each stalled plan, solve with jumps free under the cap (c = 10, ρ = 0, small reg), 100 iterations, μ₀ = 1e-3, judged on the jump-inclusive rollout.
  - Record: goal reached or not; jump travel per finger; number of jump clusters (runs of consecutive steps with |r| > 1e-3); minimum gap along the rollout (tunnel check); whether jumps occur while the finger is loaded.
  - Supports H2: ≥ 20/24 reach the goal, and ≥ 80% of jump travel is in ≤ 3 clusters per finger.
- **Decision.** H1 or E1b positive → build the full pipeline (E2). Both negative → fallback F1.

### E2. Full relocation pipeline (two to three days)

- **E2a.** `reloc_lms.py` with the §4.A schedule on fingers-hard 0:24, two runs.
  - Primary outcome: stage-B clean exits (ghost pricing: 2/24) and `true_ok` (baselines: 6/24 one start, 7/24 ghost pricing, 15/24 five starts, 21–23/24 windows, and E0c).
  - Pass for H3: clean exits ≥ 15/24 and `true_ok` ≥ 15/24 in both runs. Strong pass: ≥ 20/24.
  - Also report median iterations and wall time against E0c and against WVCP S2 measured solo in the same session.
- **E2b, regressions.** fingers 0:24 (≥ 22), PushSphere2d 0:10 (10), knob 0:20. On knob no regrasp is needed (the pusher orbits), so relocation should rarely be invoked and the result should equal the discovery recipe's. A drop on knob means jumps are being used as a cheat; inspect the jump share.
- **E2c, ablations on fingers-hard** (one run each unless the difference is within noise):
  - price without the load weight (N term removed): tests whether the unloading incentive matters;
  - cap homotopy instead of price (ρ fixed at the stage-A value, c shrunk 10 → 3 → 1 → 0.3 → 0);
  - c ∈ {3, 10, 30}; κ₀ ∈ {0.01, 0.1, 1}; f_ref × {0.1, 1, 10};
  - jumps on from iteration 0 at ρ = ρ_crit measured after 25 discovery iterations (does relocation also speed up the approach and the migration around the object?).
- **Diagnostics to log per phase:** rollout goal, jump share, total real actuated travel, number of make/break events per fingertip, consistency residual, status. The stage-B trace of jump share against ρ is the direct analogue of the seed-0 trace in §1.1 and is the first thing to look at when a seed fails.

### E3. Explicit consistency (two days)

- **E3a, unit equivalence.** On 200 states sampled from saved plans of fingers, knob and Allegro (`AllegroBallTableHard`): at the SAP solution, the B1 residual norm < 1e-6 (relative to the momentum scale) and the B2 residual < 1e-6; next states equal `dynamics.true_step` to 1e-8; repeat at smoothing multipliers 1 and 0.001 and at states with a joint at its limit.
- **E3b, steering test (do before any benchmark of B1).** PushSphere2d 0:10 with the discovery recipe that solves it under LMS (establish that baseline first with the same schedule; the 2026-11-14 handoff shows the pusher starting goal-side and migrating). Log the alignment cosine between pusher→object and object→goal per iteration, as `followup` diagnostics did.
  - Prediction: B2 migrates like LMS; B1 approaches and stays goal-side.
  - If B1 does migrate, the steering concern is wrong and B1 becomes the preferred variant.
- **E3c, the μ₀ question.** B1 (if it passes E3b) or else B2: knob 0:20 and fingers 0:24 at μ₀ = 0.1 and at 1e-3, two runs. LMS reference (planning success / notes): knob needs 0.1, fingers needs 1e-3. Supports H5 if one μ₀ is within 3 seeds of the better LMS setting on both tasks.
- **E3d, cost.** `followup/scripts/iterprof.py` on a 100-step fingers window and an Allegro window: linearize, line search, search direction, total per iteration, and peak GPU memory, for LMS, B2 and B1. Supports H4 if total per-iteration time drops ≥ 20% with success within noise on fingers-hard (two runs) and knob.

### E4. True-law acceptance (two days)

- **E4a.** C1 on top of the one-start LMS recipe, knob 0:20, two runs. Baselines: one-shot open-loop 2/20 (`B01` and `B001`), ghost pricing 6/20 (11/20 with best verified phase), TVLQR-tracked 12/20 for `B01` and 17/20 for the best one-start arm (`V0.1`), windows 10/10. Pass for H6: ≥ 10/20 open-loop.
- **E4b.** C1 on fingers-hard and fingers: no worse than the final-phase result on any seed by construction of the incumbent; check that this holds, and count how many seeds improve.
- **E4c.** Burst length k ∈ {10, 20, 50}; with and without the smoothing accept/reject (fixed ladder as control).
- **E4d (only if E4a passes).** C2 in `ippas.py`; compare the count of `restoration_failed` statuses and success on the E0a arms.

### E5. Combination (one to two days)

- A + C1 (jump-inclusive true-law incumbent through stages A–C; stage C then needs no separate walk-down), then + B2 if E3 passed.
- Full set: fingers-hard, fingers, knob, PushSphere2d, two runs each, with timing solo.
- **Overall success criteria for the one-shot method:**
  - fingers-hard ≥ 20/24, fingers ≥ 22/24, knob ≥ 14/20 open-loop, PushSphere2d 10/10;
  - one start, held init, no seeds;
  - largest smoothing multiplier used ≤ 1 (the thread-jar recipe needs 100);
  - median wall time per seed no more than WVCP S2 measured solo in the same session.

### E6. Wider tasks (after E5)

- `PushBox2d` 0:6 (the approach around the box takes 1.2 s; windows needed lookahead for it; with jumps on from iteration 0 a relocation of the pusher is the direct analogue).
- Allegro with link clearance only (`AllegroBallTiltLargeC`, `AllegroBallPalmDownLargeC`, `AllegroJarC`, `AllegroJarThreadLargeC`): the plain Allegro tasks let links pass through the ball and their large-angle results are not physical.
- `GripperBookEdgeSimpleStart` (0/5 with every planner so far; the gripper never goes under the overhang). This is the hardest test of whether relocation gives the missing detour.

## 6. Fallbacks

**F1. E1 negative (relocation has no first-order value, and free jumps do not reach the goal).**

1. Look at the stall classes from E0b. If stalls are roll-offs with no joint near its range, joint-space jumps may be the wrong variable: test a jump of the *contact point on the object* (a per-finger lifted application point p_t on the object surface with price |cf| · ‖p_t − nearest point of the finger‖, free to move between steps). Same E1 protocol.
2. Test whether the stall is a saddle rather than a minimum: evaluate the true-law cost along a hand-built ratchet direction (return by δ with the normal force reduced by a factor s, then stroke by δ) on a grid of (δ, s). A decrease that is second-order in (δ, s) supports D2 and points to a negative-curvature step in the solver; no decrease at any small amplitude means a finite barrier, and only decomposition or relaxation can cross it.
3. Adopt E0c (stall-triggered continuation) as the method. It already satisfies the constraints on starts, seeds and initial guesses, and costs one solve per stroke.

**F2. Stage B fails again (jumps reach the goal but cannot be priced out; H3 false).** In order of effort:

1. Cap homotopy instead of price (E2c) if not already tried.
2. **Constructive exactification.** For each jump cluster of travel D on joint j at step t*: insert ⌈|D| / (v_max h)⌉ steps of saturated control on that joint at t*, shift the later controls by that many steps, and drop the same number of idle steps from the end (E0b measures how many exist). Roll out under the true law, then run the ordinary LMS polish from that rollout with jumps off. The initial guess is generated by the method itself, deterministically.
3. Realize each jump cluster by a small sub-solve: free-space transit of the finger between the pre- and post-jump postures over the idle steps, object held by the law.
4. If the sticking point is loaded jumps (jumps happen while N is large), add a hard complementarity-style cap |r_t,j| ≤ r_cap · max(0, 1 − N_t,j / N_small) before raising the price.

**F3. B does not deliver.**

- B1 fails steering (expected): keep B2.
- B2 is slower because the identity block is lost: keep the SAP-based consistency; B is then dropped, and A and C are unaffected.
- The μ₀ dependence remains: test the untried barrier shift δ = c·μ on the lifted forces (`cf_shift` exists as an opt-in; fixed δ = 0.1 removed the fingers clamp but broke fingers-hard at low μ). Otherwise keep the lazy second start (μ₀ = 0.1 only when the 1e-3 start misses under verification), which is deterministic.

**F4. C1 does not help knob (open-loop sensitivity dominates).**

1. Judge with a closed-loop rollout: TVLQR about the candidate under the true law (`followup/scripts/lqr_eval.py::tvlqr_true`) as the merit. One-start knob plans reach 2/20 open-loop but 12–17/20 with it.
2. Segment the incumbent: true-law rollouts restarted every K steps from the accepted incumbent's states, so one sensitive stretch cannot spoil the whole merit.
3. Shape the cost against flick-and-coast (the knob-velocity stage weight of `PushSquareKnobTableQS` made consistent plans work open-loop 4 of 5 times).
4. Keep windows for knob-class tasks and say so; the regrasp result does not depend on this.

**F5. Nothing one-shot reaches the E5 criteria.** The recommended recipe stays WVCP S2 with `--best-phase --dyn-hess 0,0,0,0,0` (PRINCIPLES.md and the 2026-11-21 speed results). A and C1 can still be evaluated *inside* windows: relocation on verified window misses instead of the second start and the split, and the true-law incumbent instead of the per-phase checks.

## 7. Pitfalls already paid for

- Package edits invalidate the export cache; keep new formulations standalone, and do C2 last.
- An unconverged constraint is where the cheat goes. Judge every stage on the rollout that includes the relaxation variables, and restart phases from it.
- Phases warm-start only the primal. Restart the barrier at 1e-3 after discovery; a restart at 0.1 undoes near-converged contact.
- Stop at a tolerance 10× tighter than the success tolerance (0.001 vs 0.01).
- Return the best verified phase, not the last one.
- LMS dynamics ignore joint-limit forces: keep joint ranges as hard state bounds unless the limit rows are lifted (B2) or the full law is used (B1), and verify with the full-law rollout (`full_law_rollout`, the default).
- Almost every phase ends at its iteration cap. Time is proportional to caps, and "converged" statuses are rare; do not use solver status as a success signal.
- Compare arms as rates over two runs; single-seed flips are noise unless deterministic flags are on.
- Time one job at a time; shared-GPU times were inflated up to 8×.
- The far-field margin, velocity bound and matched lookahead (`far_field_margin=0.01`, `velocity_bound=5`, `match_lookahead=True`) stay on in every arm; without them plans use force at a distance.

## 8. What is not known

- Whether stalls in the actual IP-PAS runs look like the three prototype plans of §1.2 (E0b).
- Whether a relocation has first-order value at a roll-off stall (E1). The argument in §4.A is strongest for joint-limit stalls, and the prototype stalls are not at joint limits.
- Whether pricing jumps out is continuous in practice. The substitute argument (D3) is the reason to expect it; the ghost result (2/24) is the reason to doubt any price-out stage until measured.
- Whether reverse-mode differentiation through the SAP `custom_jvp` works for a full-horizon rollout (needed for ρ_crit; forward mode is the fallback).
- Whether IP-PAS accepts the B1 and B2 equalities without `eq_identity_cols` at acceptable cost, and how the B1 row scaling interacts with the filter.
- How jumps interact with gravity-loaded grasps (Allegro tilt and palm-down), where releasing a finger is not free.

## 9. File map

| Path | What |
|---|---|
| `scripts/stage_stats.py` | Table of §1.1 and §1.3 from the priced-LMS rows |
| `scripts/ghost_where.py` | Table of §1.2 from the saved prototype plans (CPU) |
| `results/` | Empty; put new JSONL rows and plans here |
| `../handoff_2026-11-14/followup/scripts/priced_lms.py` | Template for `reloc_lms.py` (stages A/B/C, `crit`, `rolled`) |
| `../handoff_2026-11-14/followup/scripts/pl_run.py` | Runner and row schema; add `METHOD=reloc` |
| `../handoff_2026-11-14/followup/scripts/xp.py`, `results/pricing_2026-11-21/scripts/{mkspec.py,lane.sh}` | Baseline arms `B01`, `B001` |
| `../handoff_2026-11-14/followup/scripts/wvcp.py` | Windowed planner; source for the E0c continuation loop |
| `../handoff_2026-11-14/followup/scripts/{lqr_eval.py,iterprof.py,hard_tasks.py}` | TVLQR evaluation, per-iteration profile, harder tasks |
| `../../mjx/_src/solver_sap.py` | `Context.create`, `_calc_cost_gradient`, `_calc_constraint_impulse`, `calc_impulse(vc)` (component B) |
| `../../trajopt/_src/transcriptions.py` | `lifted_shooting_transcription`, `true_step`, `_step_given_efc_force` |
| `../../trajopt/_src/fatrop_ref/ippas.py` | `IpPasSolver` (`ineq_param`, `equality_param`, `eq_identity_cols`, `stop_fn`, `_enter_resto_or_fail`) |
| `../../examples/methods/ippas_lifted_multiple_shooting.py` | Wrapper: `solve`, `rollout`, phases and starts |


## 10. Results of the 2026-11-22 session

All rows are in `results/*.jsonl` (one row per task, label and seed); `python scripts/summarize.py` prints every count quoted here. Success is always `true_ok`: true-law (full law, joint limits included), open-loop goal cost < 0.01 from x0.

**Timing caveat.** Another process (WVCP runs from a different session) used the GPU for most of the session, and 2–6 of these jobs ran at once. Wall times elsewhere are inflated 2–5× and comparable only within a group; §10.8 is the like-for-like timing.

### 10.1 Summary

- **New one-shot recipe, "R" (restarted, true-law-accepted IP-PAS bursts; `scripts/c1_accept.py`):** fingers-hard **24/24 in each of four runs** (one with deterministic ops), as in the three runs of its precursors with the terminal boost (B001 one start: 3 and 5/24; WVCP S2 windows: 21–23/24). Median 94 iterations against B001's 355; **6.0 s median per seed vs 18.3 s for WVCP S2** on the same idle GPU (§10.8). Also PushSphere2d 10/10, PushSphere2dHard 10/10, AllegroBallTableHard 10/10, fingers 24/24 (median 42–62 its), PushBox2d 4/6 at μ₀ = 0.1 and **6/6 (two runs) with the TVLQR projection** (one-shot before: 1/6; windows: 5/6). PushCircularKnob and FingerCircularKnob stay unsolved one-shot. One start, held init, zero controls, smoothing multiplier ≤ 1, and the returned plan is an exact true-law trajectory.
- **Knob:** R plus a TVLQR projection (the applied controls of a true-law closed-loop rollout, still an exact open-loop trajectory) gives **15/20** open-loop with the smoothing ladder starting at 10 and the level-rule fix (variant R10; 10/20 if smoothing stays ≤ 1). Projection after the wide-smoothing discovery (100, then 10) with bursts gives **18/20**. One-start baselines: 2/20; windows: 10/10.
- **Component A** (relocation jumps) failed at E1 and was stopped. **B1** cannot discover contact. **B2** is correct and 2.3× cheaper per iteration, but needs about 3× the iterations.
- The plan's diagnosis (§2) did not survive E0b: real IP-PAS one-start plans already regrasp. The fingers-hard failures were not a missing second stroke but an inner solve that stops making true-law progress; periodic restarts with true-law acceptance fix that.

### 10.2 Verdicts on the plan

| | Hypothesis / component | Outcome |
|---|---|---|
| E0b | Stalls look like the prototype's single stroke (§1.2) | **No.** Fingertip make events: median 5 (1–9) per failing seed; a joint near its range at the stall in 1/21 |
| H1 | Large first-order value of a relocation at stalls | **No.** 4× (not 10×) at multiplier 1, none at 0.1; the maximum is in the approach (t = 6–15), after the stall in 1/21 |
| H2 | Free jumps reach the goal, sparse in time | **No.** 1/21; jumps carry 81% of the travel, ~9 clusters per joint, and tunnel ~10 cm into the object; a 5 mm penetration guard does not change this |
| A | Priced relocation | **Stopped at E1** (F1); E2 not run |
| E0c | Stall-triggered continuation | 6/24 (from 3/24) |
| H6 / C | True-law acceptance | **Yes**, in the form of §10.4 (recipe R): fingers-hard 24/24, PushSphere2d 10/10. On knob only with the TVLQR projection (§10.5): 10/20 at smoothing ≤ 1, 14–15/20 at ≤ 10 (H6's bar: ≥ 10/20 open-loop) |
| H4 / B2 | Explicit consistency: same solutions, cheaper | Same solutions (< 1e-9 residual); per iteration 2.3× cheaper, linearization 7× cheaper; but fewer successes at equal iterations (PushSphere2d 6/10 vs 10/10; 9/10 at 3× iterations) |
| H5 / B1 | Velocity lifting: one μ₀, but no steering | Worse than predicted: the iterate never leaves the start (PushSphere2d 0/10). Dropped (F3) |

### 10.3 E0 and E1: baselines, stalls, and why relocation was dropped

**Baselines** (one start, held init, 350 its; `e0a_r1.jsonl`, `e0a_r2.jsonl`):
- Fingers-hard B001: 3 and 5/24. In run 1 the plan itself reaches the goal on 8, and 5 of those miss under the true law.
- Knob: B001 2/20 (plan 8), B01 2/20 (plan 12).

**E0b** (`e0b.jsonl`, `scripts/e0b_stall.py`), the 21 failing seeds of run 1:
- They are multi-stroke attempts: max make events per fingertip pair 1–9, median 5.
- The rotation fraction reached is 0.29–1.08 (median 0.69).
- Stalls are spread over steps 54–199; 4 seeds are still progressing at step 200.
- A joint is near its range at the stall in 1/21.
- 21% of all states in B001 plans have a joint-limit row active, because B001 runs without state bounds and LMS dynamics ignore limit forces. This is one way plans reach the goal on paper and miss under the full law.

**Relocation** (`scripts/reloc_lms.py`, `scripts/e1_reloc.py`, `e1.jsonl`, `e1_guard.jsonl`):
- Unit checks: (b) and (c) are exact. Reverse mode through the SAP `custom_jvp` works for the 200-step horizon (finite differences agree to 1e-8). (a) fails: r_cap = 0 does not reproduce LMS iterates, because the zero-width cap rows change the IP path.
- E1a: V is 81 vs 20 at multiplier 1 (stalled vs solved, n_solved = 3), and 10.7 vs 12.6 at 0.1. The largest |G| is in the approach in 20/21 plans; 2.5% of the |G| mass lies after the stall; the sign is against the stroke in 11/21.
- E1b: at zero price the jumps act as a teleport-and-penetrate impulse source, not a relocation (numbers in §10.2).
- F1.1 (contact-point jumps) and F1.2 (saddle test) were not run: E0b removed their motivation.

### 10.4 Recipe R: restarted, true-law-accepted IP-PAS bursts

```
incumbent = (zero controls, their true-law rollout)          # no separate discovery phase
k = 20; smoothing ladder 1, 0.1, 0.01, 0.001; start at 1
repeat until true-law goal < 0.001, or 250 iterations, or k < 5:
    if no burst accepted yet:   burst = IP-PAS k its, mu_init = mu0, mu_min = 1e-2   (= phase D, in chunks)
                                start = last burst's iterate (continue); on reject double k (<= 100)
    else:                       burst = IP-PAS k its, mu_init = 1e-3, mu_min = 1e-4
                                start = rollout of the incumbent's controls under the law at this smoothing
                                        (after a reject: continue from the last burst's own iterate, at most
                                         twice; then the rollout again at the last accepted level, or one
                                         level up if already there, with k halved)
    candidate = full true-law open-loop rollout of the burst's controls
    accept iff candidate goal < incumbent goal  -> next burst one smoothing level lower
    once the incumbent is < 0.03: terminal weight Qf x 10 inside the bursts (goal measured with the task's Q)
return incumbent                                                # an exact true-law trajectory
```

Command (fingers-hard; the same flags serve PushSphere2d, fingers and PushBox2d):

```bash
python scripts/c1_accept.py FingersSphere2dRandomizedHardLong 0:24 R1c out.jsonl \
    --mu0 1e-3 --qf-boost 10 --disc-mode none --start hybrid --disc-mumin 1e-2
```

**Results** (`c1_recipe.jsonl`, `c1_fh_*.jsonl`, `c1_ps_*.jsonl`, `c1_f_*.jsonl`, `c1_e6.jsonl`):

| Task | R | Earlier C1 variants | Baselines |
|---|---|---|---|
| Fingers-hard (24) | **24, 24, 24, 24** (R1c, timing r1, r2, deterministic ops); its median 94–116, max 256; final goal median 7e-4, max 4e-3 | 21, 20 (no boost); 24, 24 (boost); 24 (no discovery + boost) | B001 3, 5; E0c 6; M5 15; WVCP S2 21–23 (24, 24 in §10.8) |
| PushSphere2d (10) | **10, 10** (its median 42) | 7 (discovery returned do-nothing on 3 seeds, see below) | LMS 10 |
| PushSphere2dHard (10) | **10** (its median 62) | – | M5 20/20 |
| AllegroBallTableHard (10) | **10** (its median 42) | – | M5 20/20 |
| FingersSphere2dRandomized (24) | **24, 24** (its median 42) | 24, 24 | B001 23 |
| PushBox2d (6, held out) | 2 (μ₀ 1e-3); 4, 4 (μ₀ 0.1; same misses: seeds 3, 5); **6, 6 with the TVLQR projection** (μ₀ 0.1) | 3, 4 | one-shot 1, WVCP 5 |
| PushCircularKnob (6, held out) | 0 (R, μ₀ 1e-3, 3 seeds run); 0 (R + projection, ladder from 10, μ₀ 0.1; misses 1.9–19) | – | one-shot 0/6, WVCP V3 6/6 |
| FingerCircularKnob (1, held out) | 0 (R: 19.9; R + projection, ladder from 10: 4.5) | – | one-shot 0/1, WVCP 1/1 |
| PushMultiSphere2d (6, held out) | **6** (its median 42) | – | one-shot 6/6, WVCP V3 6/6 |
| GripperBookEdgeSimpleStart (5) | – | 0, 0 | 0 with every planner |
| AllegroBallTiltLargeC (5), PalmDownLargeC (5), AllegroJarC (3) | – | 0, 0, 0 (tilt and palm-down: the discovery drops the ball, cost ~4e5; jar: 0.22–0.78) | one-shot 0/10 on tilt; windows solve it. AllegroJarC B001: 0/3 (0.012, 0.038, 1.55) |

**How it works** (fingers-hard, from the burst histories and the ablations):
- On 13/24 seeds the true-law goal is first hit after **42 iterations**: one 20-iteration burst at smoothing 1 (true-law goal median 0.086), a restart from its rollout, and one burst at 0.1 (median 0.009). All seeds hit by iteration 147.
- After the second burst the smoothed plan and the true law agree to 8e-4 (median).
- Every burst runs to its iteration cap; status is never a success signal (as before).

| Fingers-hard ablation (24 seeds, one run each) | true_ok |
|---|---|
| R (rollout restarts, true-law acceptance, boost) | 24 |
| restarts from the burst's own iterate (fresh duals and barrier, no rollout projection) + acceptance + boost | 22 |
| rollout restarts, **every burst kept** (no true-law judgment), no boost | 16 |
| rollout restarts + acceptance, no boost (C1 runs 1, 2) | 21, 20 (all misses 0.0100–0.0116) |
| fixed smoothing ladder (1 → 0.001 regardless of accept), acceptance, no boost | 22 |
| R with k = 10 | 24 (its median 66) |
| R with k = 50 | 21 (misses 0.013–0.014; its median 255) |
| R + TVLQR projection (knob's option; bursts restart from true-law states) | 13 |
| R with the ladder starting at smoothing 10, no projection | 0 (nothing is ever accepted at smoothing 10, and the rule only descends after an accept) |
| same + descend-on-stall (R10) | 24 (its median 132) |
| R + projection + ladder from 10 (knob's 14/20 settings) | 20 |
| a real 100-iteration discovery phase D before the bursts (+ boost) | 16 |
| B001 (D, P and walk-down phases, 355 its, no restarts) | 3, 5 |

Reading:
- The IP-PAS iteration stops making true-law progress after a few tens of iterations; restarting it pays. Shorter bursts are as good or better (k = 10: 24/24 at 66 iterations), longer ones worse (k = 50: 21/24).
- Restarting with fresh duals and barrier alone gives most of the gain; projecting onto a rollout and judging by the true law add the rest.
- The near-misses of plain C1 are the objective's own optimum (plan and true law agree at ~0.011), and the terminal boost removes them. The 10× terminal weight tried in windows had "no effect" (PRINCIPLES §4) because those misses had another cause.
- A long discovery phase on fingers-hard leads into the non-rotating clamp (P4); R keeps the discovery barrier only until the first accepted burst (20 iterations on fingers-hard).
- PushSphere2d needs that discovery barrier: with the post-acceptance settings (μ floor 1e-4) from the start, the pusher never moves (0/10). This is P4 again: the force barrier is the contact attraction.
- The TVLQR projection that knob and PushBox2d need (knob: 10/20 with it, 14/20 with it and the ladder from 10, against 1–4/20 for every variant without it; PushBox2d: 4 → 6/6) **hurts** fingers-hard (13/24) and costs PushSphere2d one seed (9/10): there the smoothed-law rollout is the better restart point, and the closed-loop candidates lead the incumbent astray. Projection is a task-class option (long open-loop pushing), not part of R.
- The level rule has a blind spot: it only goes down after an accept. If nothing is accepted at the top level, it never reaches the levels that would work (ladder from 10 without projection: 0/24). A first fix, stepping down a level while continuing from the stuck iterate (`--descend-on-stall`), did not help (0/17 before it was stopped): after the step down the bursts kept starting from the smoothing-10 iterate and returned almost immediately. The working fix (R10, below) restarts from the incumbent's rollout at the lower level after 60 iterations per level: 24/24.

**Variant R10: ladder from smoothing 10 plus a working level-rule fix** (`--ladder 10,1,0.1,0.01,0.001 --descend-on-stall`). While nothing has been accepted, each level gets 60 iterations (20 + 40, continuing from the iterate); then the rule steps one level down and restarts from the incumbent's rollout. Single runs:

| | Fingers-hard | Fingers | PushSphere2d | PushSphere2dHard | AllegroBallTableHard | PushBox2d (+ projection, μ₀ 0.1) | Knob (+ projection, μ₀ 0.1) |
|---|---|---|---|---|---|---|---|
| R | 24 | 24 | 10 | 10 | 10 | 6 | 10 (14 with ladder from 10, no descend) |
| R10 | 24 (its median 132) | 24 | 9 | 10 | 9 | 5 | **15** |

R10 trades a seed on three easy tasks for one more knob seed. It is the closest thing to one recipe for both task families: same flags except μ₀ and the projection, largest smoothing 10. R stays the default for smoothing ≤ 1.

**A bug that shaped the earlier C1 numbers.** `IppasLiftedMultipleShooting` with `best_tol` and a one-phase schedule tracks the best consistent iterate in that phase. When the final iterate is not consistent, it returns the **static start** (exactly feasible, do-nothing). The first C1 runs called it for discovery, and it returned do-nothing on 24/24 fingers-hard seeds, 35/40 knob runs and 3/10 PushSphere2d seeds. Those "C1" rows are therefore bursts from the held start after 100 wasted iterations, which is how the no-discovery recipe was found. `--disc-mode last` gives the real phase-D iterate.

### 10.5 Knob: TVLQR projection

On knob the bursts often end with the smoothed plan at the goal while the open-loop true-law rollout of the same controls misses by 0.2–4 (400-step pushing). An acceptance test alone cannot fix that: C1 variants with k = 20/50, objective merit, the QS cost, and the wide-smoothing discovery all give 1–4/20.

**Projection** (`--project lqr --start true`):
- TVLQR-track the burst's plan under the full true law (linearized through the planning law at the burst's smoothing; Q = diag(1 on q, 0.1 on v), R = 0.01 I as in `lqr_eval.py`).
- Take the **applied** controls u_k = u_plan,k + K_k (x_k − x_plan,k) as the candidate. Their open-loop replay reproduces the closed-loop trajectory exactly, so the candidate is an exact true-law trajectory, judged on the unchanged open-loop metric. This is the iLQR forward pass with feedback.
- Bursts then start from the incumbent's true-law states.
- In simulation this is exact. On hardware the same TVLQR gains remain available as feedback.

| Knob arm (20 seeds) | true_ok | Largest smoothing |
|---|---|---|
| C1 (bursts from do-nothing, see bug), μ₀ 0.1 / 1e-3 | 1 / 1 | 1 |
| C1 + projection, k = 50 (discovery mostly do-nothing, see bug) | 6 | 1 |
| **V-style discovery (smoothing 100, then 10, μ 0.1, 150 its) + projection + bursts k = 50** | **18** (misses 0.14, 0.06) | 100 |
| same with the real discovery iterate (`--disc-mode last`), two runs | 18, 18 (misses 0.14, 0.06 both times) | 100 |
| **R + projection** (μ₀ 0.1, no smoothing above 1) | **10** | 1 |
| R + projection, smoothing allowed to rise to 100 on rejects, k = 50 | 10 | ≤ 100 |
| **R + projection, ladder starting at 10** (10, 1, 0.1, 0.01, 0.001), two runs | **14, 14** (misses 0.016–0.37, all near) | 10 |
| R + projection, ladder starting at 100 | 13 | 100 |
| R + projection, ladder from 10, budget 500 instead of 250 | 14 (the same six misses) | 10 |
| R10: R + projection, ladder from 10, descend-on-stall | **15** (misses 0.016–0.37) | 10 |
| B001 / B01 (one start) | 2 / 2 | 1 |
| WVCP S2 (windows) | 10/10 | 1 |

In the 18/20 arm most of the work is done by the projection of the discovery plan: after discovery + projection the median goal is already 0.001 and 11/20 seeds succeed before any burst; the bursts add 7 more. This is the known TVLQR-tracked success of V0.1 plans (17/20 on 2026-11-21) turned into an exact open-loop plan. The E5 criterion "largest smoothing ≤ 1" is not met by this arm.

### 10.6 B: explicit consistency

`scripts/explicit_lms.py` (B1, B2), `scripts/e3a_unit.py`, `scripts/e3_run.py`, `scripts/e3d_prof.py`; rows `e3b.jsonl`, `e3b_x3.jsonl`, `e3c.jsonl`, `c1b2_*.jsonl`.

- **E3a** (192 states from B001 fingers-hard plans, multipliers 1 and 0.001, reference SAP solve at tolerance 1e-13):
  - B2 residual < 1e-9 where no limit row is active; B1 residual ≤ 7e-7 everywhere (it includes the limit rows).
  - B1's next state equals `true_step` exactly; B2's v⁺ equals the LMS dynamics' v⁺ to 1e-15.
  - At the default SAP tolerance (1e-5) the SAP output itself has residuals up to 0.1–0.4 in these forms.
  - B2, like LMS, is wrong where a limit row is active; lifting the limit rows was not done.
- **E3b steering** (PushSphere2d, pusher starts goal-side, B001-shaped schedule, 355 its): LMS 10/10, end cosine ≥ 0.94; B2 6/10, migrates (end cosine 0.37–1.0), 9/10 with 3× iterations; B1 and B1 with equality-row curvature 0/10, the pusher never moves.
- **E3c:** fingers 0:24 at 355 its: LMS 24, B2 22. The μ₀ question was not pursued: B2 keeps the barrier, and B1 does not discover contact.
- **E3d** (fingers, H = 100, contended GPU):

| | Per iteration | Linearization | One constraint evaluation |
|---|---|---|---|
| LMS | 82 ms | 53 ms | 86 ms (SAP Newton while-loop) |
| B2 | 36 ms | 7 ms | 0.5 ms |
| B1 | 18.5 ms | 1.4 ms | 0.7 ms |

- **B2 inside C1:** fingers-hard 7/24 (LMS: 21), PushSphere2d 10/10.
- **Reading:** B2 is a correct and cheaper inner formulation, but its Newton path converges more slowly without the condensed identity block and the implicit SAP derivative. Keep LMS as the default; B2 is worth revisiting where the SAP loop dominates (Allegro, the book).

### 10.7 What to do next

1. **Adopt R as the one-shot recipe for fingers- and sphere-type tasks** (it solved every fingers, fingers-hard, PushSphere, PushMultiSphere and AllegroBallTableHard seed it was run on), with the projection for pushing tasks (PushBox2d 6/6). Also try R inside WVCP windows in place of the second start and the split (F5): R needs ~4× fewer iterations than B001.
2. **Knob-class tasks:** projection + wide-smoothing discovery is one-shot at 18/20 (largest smoothing 100); R10 (ladder from 10 + the level-rule fix) + projection gives 15/20 with only near misses. Without projection R10 keeps fingers-hard at 24/24, so R10 with a per-task-class projection switch is close to one recipe (§10.4). R + projection with smoothing ≤ 1 gives 10/20; 6 of its 10 misses are far (3.9–25), on seeds where the bursts at smoothing 1 never find the right side of the knob, which is the far-field basin problem of P4, not a fidelity problem. A unified recipe needs a discovery that widens the basin only when the first bursts fail; letting the accept/reject rule raise smoothing on rejects (`--up 3`) did not do it (10/20), because the first burst is usually *accepted* (any motion beats do-nothing) and the ladder then only goes down.
3. **Gravity-loaded Allegro, the jar and the circular knobs** (PushCircularKnob, FingerCircularKnob) fail before acceptance can act; windows remain the method there.
4. **C2** (rollout reset in place of restoration inside `ippas.py`) was not done (its E4a gate failed as worded). R's mechanism, restarts from fresh duals and exactly feasible points, is the argument for building it now: it would move R into the solver.
5. **Not run:** E2 (A stopped), E3 on Allegro and peak memory, F1.1, F1.2. Only R on fingers-hard was rerun with deterministic ops (24/24); the other arms are single non-deterministic runs unless two are listed.

### 10.8 Timing (like for like)

Fingers-hard 0:24, WVCP S2 with the recommended flags (`--best-phase --dyn-hess 0,0,0,0,0` added, as in F5) and recipe R, run back to back by `scripts/timing_pair.sh`. Warm compile caches; times include the first seed's cache loading.

| Run | Arm | true_ok | Total | Median / seed | p90 | Max | Final goal median / max | Median its |
|---|---|---|---|---|---|---|---|---|
| r2 (GPU otherwise idle) | WVCP S2 | 24/24 | 504 s | 18.3 s | 33 s | 42 s | 0.0015 / 0.0094 | – |
| r2 (GPU otherwise idle) | **R** | **24/24** | **190 s** | **6.0 s** | 15 s | 21 s | 0.0006 / 0.0038 | 105 |
| r1 (shared with another session's job for part of the run) | WVCP S2 | 24/24 | 796 s | 18.8 s | 50 s | 158 s | 0.0015 / 0.0094 | – |
| r1 (shared, as above) | R | 24/24 | 193 s | 7.1 s | 15 s | 23 s | 0.0007 / 0.0036 | 116 |

- R is 2.7× faster in total than WVCP S2 on an idle GPU (3× by median) and ends closer to the goal (max 0.0038 vs 0.0094).
- It meets every E5 fingers-hard criterion: ≥ 20/24, one start, held init, largest smoothing multiplier 1, and median wall time below WVCP S2 measured in the same session.
- WVCP S2 got 24/24 in both runs here; 2026-11-17 reported 22, 22 (run-to-run noise).
- R's six runs across its variants (boost r1, r2, no-discovery, R1c, timing r1, r2) are all 24/24.

### 10.9 New files

| Path | What |
|---|---|
| `scripts/c1_accept.py` | Recipe R and every C1 variant: `--disc-mode none\|last\|wrapper`, `--start hybrid\|smooth\|true\|iterate`, `--disc-mumin`, `--qf-boost`, `--project lqr`, `--accept-all`, `--no-adapt`, `--up`, `--ladder`, `--k`, `--budget`, `--disc`, `--descend-on-stall`, `--form B2` |
| `scripts/reloc_lms.py`, `scripts/reloc_unit.py`, `scripts/e1_reloc.py`, `scripts/reloc_run.py` | Component A, its unit checks, E1, and the E2 runner (unused) |
| `scripts/explicit_lms.py`, `scripts/e3a_unit.py`, `scripts/e3_run.py`, `scripts/e3d_prof.py` | Component B (B1, B2), E3a–E3d |
| `scripts/e0b_stall.py`, `scripts/e0c_cont.py` | E0b stall classification, E0c continuation |
| `scripts/lane.sh`, `scripts/c1_queue.sh`, `scripts/e3_queue.sh`, `scripts/timing_pair.sh` | Runners; spec files are `results/spec_*.txt` |
| `scripts/summarize.py` | Every count in this section |
| `results/plans/` | Saved plans (E0a, E1b, C1 incumbents) |
| `results/NOTES_running.md` | Raw session notes |
