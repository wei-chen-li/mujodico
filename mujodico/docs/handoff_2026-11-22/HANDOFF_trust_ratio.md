# Handoff: recipe T (ratio-tested excursions) — implementation and test plan

Date: 2026-11-22 (second session of the day). Repo state: `master` at `f2fdc58` plus the uncommitted opt-ins of `../handoff_2026-11-14/followup/PRINCIPLES.md`. No package source was modified by the work described here.

Read first: `HANDOFF.md` §10 in this folder (recipe R and its ablations). This document starts where that section stops.

**Status.** Recipe T has been piloted with an emulation (§1.3). Nothing in §4–§6 has been run. The plan is ordered so that the cheap gates come first (§5, "Order of work").

**Update (third session, same day): results are in §10.** Resumable solve built and exact; T reproduced; the recommended recipe is now F5 (R + CPU rollouts + k 10 + stop 0.003 + post-success cap + discovery rule), `scripts/run_recipe.sh`.

## 0. What is being asked, and the short version

**Question.** Recipe R works, but its control logic is a set of hand-set rules: bursts of 20 iterations, restarts, a smoothing ladder with up/down moves, a ×10 terminal weight below 0.03. Is there a principled algorithm with the same benefits?

**Answer so far.** R is a trust-region method with a surrogate model, run by hand from outside the solver. The lifted, smoothed NLP is the surrogate; the open-loop true-law rollout is the real objective. Recipe T replaces R's control logic by one test: follow the solver's path while the true law keeps pace with the plan. In the pilot T matches R (fingers-hard 24/24, PushSphere2d 10/10) and is not faster.

**What this plan does.**

1. Makes T real: checkpoints without re-solving (a resumable solve), so wall time can be measured.
2. Tests whether T's one test generalizes across tasks and across its own parameters, which is the claim that would justify replacing R.
3. Tests three extensions that the trust-region view suggests: a feedback retraction for pushing tasks, the goal as a constraint, and a faster escalation.
4. Lists the options for making the solver faster without losing solve rate or generality (§4.7), with the measurements that rank them and a gate every option must pass (E11–E15).
5. Gives a fallback for each step that can fail.

**Terms used below.**

| Term | Meaning |
|---|---|
| Incumbent | The best controls so far and their open-loop true-law rollout. Always an exact true-law trajectory. |
| Plan goal `p` | Goal cost of the solver iterate's own terminal state. |
| True goal `r` | Goal cost of the open-loop true-law rollout of the iterate's controls. Success is `r < 0.01`. |
| Retraction | Rolling the incumbent's controls out under the law at the current smoothing, to get an exactly feasible start for the solver. |
| Excursion | One solver run from a retraction point until the test stops it. R's "burst" with an adaptive length. |
| Checkpoint | A point in an excursion (every `m` iterations) where `p` and `r` are measured. |
| Mistrust | The plan set a new record but the true law did not follow. |
| Stall | The plan has not set a new record for `S` checkpoints. |

## 1. Evidence this plan is built on

All runs: `FingersSphere2dRandomizedHardLong` ("fingers-hard") unless stated, R's settings (`LMS_KW`, `hess=[1,0,0]`, start = rollout of zero controls), deterministic XLA ops, single runs. Rows are in `results/trust_ratio/`.

### 1.1 The smoothing-1 model is exploited after about 20 iterations

One continuous solve at smoothing 1 with R's discovery barrier, read at several iteration counts (`scripts/diag_burst.py`, rows `diag_burst_fh.jsonl`, arm `A`):

| Seed | True goal at start | Best true goal (iteration) | True goal at it 61 | Plan goal at it 61 |
|---|---|---|---|---|
| 0 | 0.294 | 0.062 (41) | 0.226 | 0.022 |
| 1 | 0.251 | 0.049 (21) | 0.444 | 0.008 |
| 2 | 0.175 | 0.008 (31) | 0.027 | 0.003 |
| 3 | 0.129 | 0.008 (16) | 0.061 | 0.001 |
| 4 | 0.414 | 0.125 (41) | 0.266 | 0.055 |
| 5 | 0.357 | 0.069 (41) | 0.322 | 0.039 |

- The plan goal falls monotonically for 100 iterations on every seed.
- The true goal is best somewhere in iterations 16–41 and is 3.5–9× worse by iteration 61.
- R's burst length of 20 sits at the point where the plan goal first drops below the true goal.

### 1.2 The restart's active ingredient is the smoothing drop

Second excursion from R's 20-iteration point, post-acceptance barrier (1e-3, floor 1e-4), true goal after 21 iterations (same file, arms `roll1`, `roll01`, `roll001`, `iter01`):

| Seed | Rollout restart, smoothing 1 | Rollout restart, 0.1 (= R) | Rollout restart, 0.01 | Restart from the iterate, 0.1 |
|---|---|---|---|---|
| 0 | 0.047 | 0.0071 | 0.0063 | 0.038 |
| 1 | 0.085 | 0.0017 | 0.0014 | 0.0020 |
| 2 | 0.0086 | 0.0024 | 0.0064 | 0.0003 |
| 3 | 0.012 | 0.0010 | 0.0010 | 0.0002 |
| 4 | 0.161 | 0.016 | 0.016 | 0.082 |
| 5 | 0.039 | 0.016 | 0.015 | 0.018 |

- Staying at smoothing 1 after a restart is 2.4–50× worse than dropping to 0.1. All arms get fresh duals and barrier, so the dual and barrier reset is not what helps.
- At 0.01 the plan goal and the true goal agree to about 10% at every read. From iteration 21 to 41 the true goal improves on 5/6 seeds at 0.01 and on 3/6 at 0.1.
- Restarting from the iterate instead of the rollout is better on two seeds and much worse on two. The rollout makes the step reliable.

### 1.3 Pilot of recipe T

`scripts/trust_ratio.py`. Checkpoints were emulated by re-solving the same start with `max_iter = j·m`, so iteration counts are what a checkpointing solver would spend and **wall time was not measured**.

| Task | Arm | Solved | Median iterations (max) | Median iterations to `r < 0.01` | Final `r` median / max |
|---|---|---|---|---|---|
| Fingers-hard (24) | R, deterministic (`c1_recipe.jsonl`, `R1c_det`) | 24 | 105 (253) | 42 | 0.0007 / 0.0058 |
| Fingers-hard (24) | T (`t_fh.jsonl`, label `T`) | 24 | 115 (192) | 47 | 0.0009 / 0.0028 |
| PushSphere2d (10) | R (`R1c`) | 10 | 42 (189) | – | – / 0.0013 |
| PushSphere2d (10) | T without the discovery guard (`t_ps_noguard.jsonl`) | 8 | 47 | 41 | – / 0.165 |
| PushSphere2d (10) | T with the guard (`t_ps_guard.jsonl`, label `Tg`) | 10 | 47 (67) | 41 | 0.0002 / 0.0007 |

- On fingers-hard the test ended the first excursion at iteration 21 on 19/24 seeds (the others: 11, 26, 26, 31, 46).
- Excursion ends: 75 mistrust, 26 stall, 22 reached the stop tolerance. Median 5 excursions per seed.
- The fingers-hard rows were produced before the guard existed. The guard would not have changed them: in every first excursion the true record had already improved when the test fired.
- `t_fh.jsonl` also holds one row with label `T2` (an interrupted `--sigma 0.01` run); ignore it.

### 1.4 Other measurements from the same session

- **Ladder rungs** (`r_ladder_variants.jsonl`, non-deterministic, single runs, R otherwise unchanged): ladder `1,0.01,0.001` gives 24/24, median 137 iterations, 42 to reach 0.01. Ladder `1,0.001` gives 24/24, median 84 iterations, 63 to reach 0.01.
- **Burst length in R** (`c1_recipe.jsonl`): k = 10 reaches 0.01 after a median of 27.5 iterations (k = 20: 42).
- **R's start matters.** R starts from the rollout of zero controls with law forces, which is exactly feasible. A held state with zero forces is 1.6–4× worse in true goal after 20 iterations (arm `Ah` of `diag_burst_fh.jsonl`).
- **Plan/true gap on pushing tasks is not a smoothing effect.** In R's existing rows, the fraction of bursts whose true goal exceeds 3× the plan goal at smoothing 0.001 is 96% on PushBox2d (`R1c01`) and 35% on knob (`R2c_l10`), against 17% on fingers-hard.
- **Where the iterations go** (fingers-hard, from the saved histories; counts are iterations spent when the excursion or burst that got there ended):

| Arm | Median iterations to reach `r <` 0.01 | 0.005 | 0.003 | 0.001 | Median total | Iterations in rejected bursts or excursions |
|---|---|---|---|---|---|---|
| R, deterministic | 42 (24 seeds) | 63 (23) | 63 (22) | 63 (16) | 105 | 826 of 3198 (26%) |
| R, k = 10 | 27.5 (24) | 33 (23) | 33 (22) | 44 (16) | 66 | – |
| R, ladder `1,0.001` | 63 (24) | 63 (23) | 63 (21) | 63 (17) | 84 | – |
| T | 47 (24) | 47 (24) | 73 (24) | 115 (22) | 115 | 123 of 2627 (5%) |

  - With R, 60% of the median iterations come after the seed is already a success, and 8 of 24 seeds never reach the 0.001 stop tolerance: they run until the budget or the burst-length floor ends them.
  - T spends 18% fewer iterations in total than R over the 24 seeds (2627 vs 3198), mostly because a rejected excursion ends at its first checkpoint.
- **R's all-in cost** is 54 ms per iteration (median over seeds of time / iterations, `timing_c1_r2.jsonl`, GPU otherwise idle). How much of that is the solver and how much is rollouts and host work has not been measured.
- **Negative: true-residual LMS** (`scripts/js_lms.py`, `js_fh_partial.log`, two seeds). Consistency values from the true law and Jacobians from smoothing 1, in one solve. The plan equals the true law throughout, but the true goal is still 0.15–0.17 after 100 iterations (plain LMS at smoothing 1: 0.05–0.09 after 20). After R's first burst it fails with restoration errors at derivative smoothing 1 and stalls at 0.02 at 0.1, against 0.006 for plain LMS at 0.01 (one seed). **Do not re-propose it as a one-solve replacement.**

## 2. Diagnosis (interpretation of §1)

**D1. R is a surrogate trust-region method.** Its incumbents live on the set of true-law trajectories, parametrized by controls. The smoothed lifted NLP only proposes steps. The rollout is the retraction onto that set, and the true goal is the acceptance test.

**D2. The burst length is a trust radius.** The first 15–20 iterations at smoothing 1 transfer to the true law; later ones improve the plan by using force the true law does not give. IP-PAS cannot see this, because its filter measures consistency and objective of the smoothed model.

**D3. The ladder is fidelity management.** A finer smoothing is not more expensive per iteration, so the only reason to use a coarse one is range: from a no-contact state the fine model has no signal. Once contact exists the fine model is the better one.

**D4. During discovery the plan leads the true law by construction.** The lifted force exists before the contact does. A trust test that fires in that phase kills discovery (PushSphere2d 8/10 without the guard).

**D5. Two different things produce a plan/true gap.** Smoothing bias (fingers-hard at smoothing 1) is removed by lowering the smoothing. Open-loop sensitivity (pushing tasks) is not; there the retraction is the weak part, and the TVLQR projection of `HANDOFF.md` §10.5 is a better retraction.

## 3. Hypotheses

Each has a prediction that can fail.

| | Hypothesis | Prediction | Falsified if | Tested in |
|---|---|---|---|---|
| H1 | The exploitation picture of §1.1 holds on other contact-discovery tasks | On PushSphere2d, fingers and AllegroBallTableHard, a continuous solve at smoothing 1 shows the true goal turning up while the plan goal keeps falling on ≥ 2/3 of seeds, and plan and true agree within 25% at 0.01 | The true goal keeps falling with the plan on most seeds of a task (then a fixed long phase is fine there and T's test is idle) | E1 |
| H2 | A solve can be resumed exactly | 4 resumed chunks of 5 iterations give the same iterate as one 20-iteration solve, to 1e-10, under deterministic ops | Difference > 1e-6 that cannot be traced to a specific state field | E2 |
| H3 | Resumable T reproduces the emulated pilot | Same excursion ends and same final `r` as `t_fh.jsonl` and `t_ps_guard.jsonl` under deterministic ops | Any seed differs in an excursion end | E3 |
| H4 | T's wall time is close to R's | Median seconds per fingers-hard seed ≤ 1.2× R's, both alone on the GPU, same session | > 1.5× with every cadence in E4 | E4 |
| H5 | T is insensitive to its own parameters | For m ∈ {5, 10}, η ∈ {0.1, 0.25, 0.5}, τ ∈ {0.02, 0.05, 0.1}, S ∈ {3, 4, 6}: fingers-hard ≥ 23/24 and median iterations within ±25% of the default | Any single-parameter change loses ≥ 3 seeds in two runs (R's k = 50 loses 3) | E5 |
| H6 | The starting smoothing stops mattering | T from smoothing 10 keeps fingers-hard ≥ 23/24 and PushSphere2d ≥ 9/10 (R with a ladder from 10 and no extra rule: 0/24) | < 20/24 on fingers-hard | E6 |
| H7 | One setting of T covers R's tasks | Fingers 24/24, PushSphere2dHard 10/10, AllegroBallTableHard ≥ 9/10, PushMultiSphere2d 6/6, with the fingers-hard defaults | A drop of ≥ 2 seeds on any task against R's numbers in `HANDOFF.md` §10.4 | E6 |
| H8 | Persistent mistrust at the finest smoothing marks a retraction problem | With the feedback retraction switched on only in that case: PushBox2d ≥ 5/6 and knob ≥ 14/20 at smoothing ≤ 10, fingers-hard still ≥ 23/24 | Knob ≤ 10/20, or fingers-hard < 20/24 | E7 |
| H9 | The goal is a constraint; a multiplier replaces the ×10 boost | With a multiplier update on stall: no fingers-hard seed ends in 0.0100–0.0120, and median iterations no higher than with the boost | ≥ 2 seeds end in that band, or the multiplier oscillates (sign of the terminal error flips on ≥ 3 consecutive updates) | E8 |
| H10 | Faster escalation is free | Smoothing step ×0.001 after the first accepted excursion, and leaving a coarse level at the first clear true improvement: fingers-hard ≥ 23/24 with median iterations ≤ 85 and ≤ 32 to reach 0.01 | < 22/24 in two runs | E9 |
| H11 | The rollout retraction is needed; changing smoothing in place is not enough | Resuming the same solve at a lower smoothing with duals kept and the filter reset is worse than retracting (≥ 3 fewer seeds or ≥ 30% more iterations) | In-place is as good. Then T needs no restart at all and can live entirely inside the solver (§4.6) | E10 |
| H12 | Most of the run time after success is avoidable | Stopping at `r < 0.003` (or one excursion after `r < 0.01`) cuts median iterations by ≥ 35% on fingers-hard; `true_ok` cannot change, because `r` is the exact metric | The cut is < 20%, or the final-`r` distribution is judged too close to 0.01 for the intended use | E12 |
| H13 | Dynamics curvature is needed for discovery only | Gauss-Newton on the dynamics rows in every excursion after the first improvement cuts time per iteration by ≥ 25% with no task of the gate set losing ≥ 2 seeds | Fingers-hard < 22/24 in two runs, or the time gain is < 10% | E13 |
| H14 | A large share of wall time is outside the solver iterations | Rollouts, retractions and host transfers are ≥ 30% of R's 54 ms per iteration, and half of that can be removed | The share is < 15% (then only fewer or cheaper iterations can help) | E11, E14 |

## 4. Methods

Conventions: `sm` is the smoothing multiplier (planning smoothing = 1, true law = 0). `PH(sm, mu_init, mu_min)` is the phase dict of `c1_accept.py`. All new code goes in `scripts/` here, standalone, as before. Package edits invalidate the export cache (`~/.cache/mujodico_ippas/export`).

### 4.1 Recipe T, as piloted

```
u* = zeros;  r* = true goal of u*;  sm = sm0 (1);  boosts = 0;  found = False
while iterations used < budget (250) and r* > stop_tol (0.001):
    z0   = rollout of u* under the law at sm                       # retraction
    ph   = PH(sm, 1e-3, 1e-4) if found else PH(sm, mu0, 1e-2)      # R's two barrier settings
    P, R = plan goal of z0, r*                                     # records of this excursion
    stalls = 0
    every m (5) iterations of one IP-PAS run from z0, up to kmax (100):
        p, r = plan goal of the iterate, true goal of its controls
        remember the controls with the lowest r seen
        if r <= stop_tol:                       end "done"
        if P - p > tau * P:                     # the plan set a new record (tau = 0.05)
            stalls = 0
            if R - r < eta * (P - p) and (found or R < r*):   # eta = 0.25; second clause = discovery guard
                end "mistrust"
        else:
            stalls += 1
            if stalls >= S (4):                 end "stall"
        P, R = min(P, p), min(R, r)
    if the best controls seen beat r*:  u*, r* = them;  found = True
    escalate one step:  sm = max(sm_min, sigma * sm)  (sigma 0.1, sm_min 0.001);
                        once at sm_min: boosts += 1 (terminal weight x10, at most 2);
                        nothing left and no improvement: stop
return u*            # an exact true-law trajectory
```

Command (deterministic flags are required by the prefix emulation only):

```bash
cd /home/gchou/PycharmProjects/mujodico-main-dev
export XLA_PYTHON_CLIENT_PREALLOCATE=false XLA_FLAGS="--xla_gpu_deterministic_ops=true --xla_gpu_enable_triton_gemm=false"
.venv/bin/python mujodico/docs/handoff_2026-11-22/scripts/trust_ratio.py FingersSphere2dRandomizedHardLong 0:24 T out.jsonl
```

Flags: `--m --eta --tau --S --sigma --eps0 --eps-min --budget --mu0 --kmax --boosts --guard 0|1 --eager <frac>` (`--eager` is implemented and untested).

What T keeps from R unchanged: the two barrier settings and their switch at the first improvement, μ₀ per task, the rollout start, the true-law open-loop judge, the ×10 terminal weight (moved to the end of the escalation list).

### 4.2 Resumable solve (replaces the prefix emulation)

**Why this route.** The alternative is to put the test inside the solver loop (§4.6). Resuming keeps the test in Python, where the rules are still changing, and it also allows the in-place smoothing change that E10 needs.

**Facts about the solver that make it possible** (`trajopt/_src/fatrop_ref/ippas.py`):

- `IpPasSolver._solve` is `jax.jit(self._solve_impl)` and returns the full `State` (iterate, duals, barrier, filter, restoration state, linearization). Only the on-disk export path (`_exported_fn`) returns the reduced view.
- A solve that ends at its cap exits from `_check_orig` with `status = MAX_ITER` before taking a step. `S.lin` is the linearization at `S.cur` and `need_lin` is False.
- The loop condition and body are closures inside `_solve_impl` (the `cond` and `body` functions).

**Implementation steps.**

1. `scripts/ippas_resume.py`: `class ResumableIpPas(ippas.IpPasSolver)`. Copy `cond` and `body` from `_solve_impl` into a method `_loop(params, S)` with `max_iter` read from `S.max_iter`. Do not edit the package.
2. `start(params, x, w, k)`: the existing `_solve_impl` with `max_iter = k`. Returns the full `State`.
3. `resume(params, S, k, relin=False)`:
   - set `status = CONTINUE`, `max_iter = S.it + k`, `pending = P_NONE`; run `_loop`; call `_record` as `_solve_impl` does;
   - with `relin=True` (parameters changed): also set `need_lin = True` and replace `S.orig.ls` by `self._ls_reset(dtype)` so that the filter and its `theta_min`/`theta_max` are rebuilt for the new problem. Duals and barrier are kept.
4. Use it on the wrapper's solver without rebuilding anything: `lms.solver.__class__ = ResumableIpPas`. The normal `solve` path and its export cache are untouched; `start` and `resume` are two extra jitted functions, traced once per process.
5. Limits to respect: the trace and filter arrays are sized by the compiled `opt.max_iter` (100 in these scripts), so one excursion cannot exceed it. `kmax = 100` already matches.
6. `scripts/trust_ratio_rs.py`: `trust_ratio.py` with the inner `for j` loop replaced by `start` + `resume`. Keep the `State` on the device between calls; pull only `S.cur.x[-1]` and `S.cur.w[:, :nu]`.

**Known unknowns of this step.** Whether a restoration phase in progress resumes correctly (`mode == 1`); whether `_record` and the `best_tol` update at the end of `_solve_impl` have side effects that matter on resume; the per-process compile time of the two extra functions (the standalone solver in `js_lms.py` compiled in minutes under a loaded GPU; measure it alone).

### 4.3 Feedback retraction on persistent mistrust (H8)

- Trigger: an excursion at `sm_min` ends in mistrust at its first checkpoint on which the plan set a record, twice in a row.
- Action: from then on, every checkpoint also evaluates the TVLQR candidate of `c1_accept.py::lqr_project` (applied controls of a true-law closed-loop rollout about the plan; still an exact open-loop trajectory), and takes the better of the two. Excursions then start from the incumbent's true-law states with law forces, as R does with `--project lqr`.
- The switch is one-way within a solve.
- Rationale for not using it from the start: with it always on, fingers-hard drops to 13/24 in R (`HANDOFF.md` §10.4).

### 4.4 Goal multiplier (H9)

- Replace "terminal weight ×10" in the escalation list by a multiplier on the terminal error of the cost-weighted coordinates: terminal cost `Qf/2 ‖e‖² + νᵀe`, with `e = x_N − x_goal` in those coordinates.
- Update only when an excursion at `sm_min` ends in stall with `r* > stop_tol`: `ν ← ν + Qf · Q e_plan`, where `e_plan` is the plan's own terminal error at the best checkpoint. Using the plan's error is deliberate: a stalled, trusted plan is the case where the penalized optimum itself misses.
- Implementation without touching the cost code: shift the goal passed to the solver by `−ν / Qf` (`dataclasses.replace(trans.params, x_goal=...)`, as the boost already replaces `Qf`). The metric keeps the task's goal. Do this on the 2-D tasks first; quaternion goals need a tangent-space shift.

### 4.5 Faster escalation (H10)

Two independent changes, both flags of `trust_ratio.py`:

- `--sigma 0.001` after the first accepted excursion: levels 1, then 0.001. Evidence: R with ladder `1,0.001` has the lowest median total (84).
- `--eager f` (f = 0.25): at a level above `sm_min`, end the excursion at the first checkpoint whose true goal is below `(1 − f) r*`. Evidence: R with k = 10 reaches 0.01 in 27.5 iterations.

### 4.6 The test inside the solver (only after E5 has fixed the rules)

- Extend the `stop_fn` hook from `(x, w, params) -> bool` to a carried state: `check_fn(x, w, params, c) -> (stop, c)` with `c = (P, R, stalls, best_r, best_w)` stored in `State`.
- The true rollout inside the loop already exists in the wrapper's `_make_stop_fn` (`inner_verify`).
- One solve call then returns at the mistrust or stall point with the best controls. This is a package edit in `ippas.py`: do it last, after the last comparison run that depends on the current cache.

### 4.7 Speed options

Three ways to be faster: fewer iterations, cheaper iterations, less work around the solver. The options below are ranked inside each group by expected gain against risk. "Gate" is the acceptance rule of E15. None has been run inside R or T unless the evidence column says so.

**A. Fewer iterations.**

| | Option | Evidence | Expected gain | Risk to solve rate or generality |
|---|---|---|---|---|
| A1 | Stop earlier: `stop_tol` 0.003, or stop one excursion after `r < 0.01` | R: median 42 iterations to 0.01, 63 to 0.003, 105 total; 8/24 seeds never reach 0.001 | 40–60% of iterations | None for `true_ok`: `r` is the exact success metric of the returned plan. The 10× margin was introduced for windows (PRINCIPLES.md §2: stopping at 0.01 there cost seeds); in a one-shot solve nothing is stitched after the stop. Costs final precision only |
| A2 | End a failing excursion at its first checkpoint (already in T) | Rejected work: 26% of R's iterations, 5% of T's | Up to 20% of iterations against R | None seen in the pilot |
| A3 | Leave a coarse level at the first clear true improvement (`--eager`, §4.5) | R with k = 10: 27.5 iterations to 0.01 against 42 | About one third of the iterations to success | A weak first improvement may leave the fine model blind; needs the upward move of F5 if that shows up |
| A4 | Fewer smoothing levels (`--sigma`) | Ladder `1,0.001`: lowest median total (84) but slowest to 0.01 (63) | Helps only if the run continues to a tight tolerance | Interacts with A1: with an early stop the three-level default is the faster one. Decide A1 first |
| A5 | Cap the work after success: at most one escalation step once `r < 0.01` | Same rows as A1 | Bounds the worst case (R's maximum is 253 iterations) | None for `true_ok` |

**B. Cheaper iterations.**

| | Option | Evidence | Expected gain | Risk |
|---|---|---|---|---|
| B1 | Gauss-Newton on the dynamics rows after the first improvement: phase key `hess=[0,0,0]`, a runtime value, no recompile. Keep `[1,0,0]` in the discovery excursion, where the term ∂(J(q)ᵀγ)/∂q does the steering | In windows on Allegro: 46 → 27–30 ms per iteration with 11/11 (2026-11-21, `--dyn-hess 0,0,0,0,0`) | 25–40% per iteration at fine levels | Fingers with Gauss-Newton everywhere never converged on 2026-11-14. Untested after discovery only |
| B2 | SAP velocity warm start (opt-in, commit `f2fdc58`) | −5% on windows | 5% | Low; values are unchanged |
| B3 | Explicit consistency (`explicit_lms.py`, variant B2) at fine levels only | 2.3× cheaper per iteration, linearization 7× cheaper; 7/24 on fingers-hard when used for every burst | Up to 2× per iteration at fine levels | High. Needs a second compiled solver and loses the condensed identity block. Try last, and only if E11 shows linearization dominates |

**C. Less work around the solver.**

| | Option | Evidence | Expected gain | Risk |
|---|---|---|---|---|
| C1 | Measure first: split R's 54 ms per iteration into solver iterations, true rollouts, retractions, host transfers | Not measured. `c1_accept.py` pulls `x` and `w` to NumPy after every burst and evaluates the full objective with every true rollout | Decides whether group C is worth doing | None |
| C2 | Keep the `State` and trajectories on the device; one jitted function for retraction, true rollout and both goals | Follows from C1 | Unknown until C1 | None; values unchanged |
| C3 | In T, roll out under the true law only when the plan sets a record (the plan goal is free at every chunk) | T's test only needs `r` at those checkpoints | Removes most of T's extra rollouts | None; the test is unchanged |
| C4 | The test inside the solver (§4.6) | Removes one host round trip per checkpoint | Unknown until C1 | Package edit; cold compiles once |
| C5 | Screen checkpoints with a float32 true rollout and re-evaluate accepted incumbents in float64 | float32 rollouts are cheaper | Small | The incumbent's `r` must stay a float64 value. Do not extend this to the planning model |

**D. Already measured and rejected; do not repeat without a new reason.**

- float32 MJX for planning, float32 derivatives, float32 KKT factor: fingers-hard 21 → 13–14/24, or no gain on top of Gauss-Newton (2026-11-17, 2026-11-21).
- Contact-solver tolerance 1e-3: fingers-hard 21 → 13–14/24.
- `dyn_curvature='x_only'`: exact on planar tasks, not on Allegro; no end-to-end gain.
- Batched or raced starts with `vmap`: 3.4× the cost for a batch of 3.
- Reduced-tangent equality Jacobian: slower.
- XLA command buffers, peeled SAP loops: no gain (the solver is launch-bound, not sync-bound).
- Early abandon of starts, plateau stop: no gain or lost seeds.
- Coarser time step: plans do not transfer to the fine step.
- Longer bursts: R with k = 50 is 21/24 at 255 iterations.

## 5. Experiments

**Common protocol.**

- Tasks and seeds as in `HANDOFF.md` §5: fingers-hard 0:24, fingers 0:24, PushSphere2d 0:10, PushSphere2dHard 0:10, AllegroBallTableHard 0:10, PushMultiSphere2d 0:6, PushBox2d 0:6, knob 0:20. Import `hard_tasks.py` for the harder ones.
- Start: rollout of zero controls with law forces. One start, no noise.
- Metric: `true_ok` (`r < 0.01`). Also record total iterations, iterations at the first `r < 0.01`, final `r`, number and end reason of excursions, largest smoothing used, wall time.
- Equivalence tests (E2, E3) use deterministic ops. Rate comparisons use the default flags and **two runs per arm**; identical GPU runs flip up to ±3 of 24 fingers-hard seeds.
- Timing: one job on the GPU, warm caches, R and T back to back in the same session (pattern of `scripts/timing_pair.sh`).
- Rows: JSONL in `results/trust_ratio/`, one row per task, label and seed, schema of `trust_ratio.py`.

**Order of work.** E0, E1 and E12 need no new code. E2 gates everything that follows. E11 comes before any speed option. If only one day is available: E0, E12, E2, E3, E4.

### E0. Reproduce (one hour)

- Re-run `trust_ratio.py` on fingers-hard 0:6 and PushSphere2d 0:10 with deterministic ops. The rows must equal `t_fh.jsonl` (label `T`) and `t_ps_guard.jsonl` in every excursion end.
- If they differ: check that the deterministic flags are set and that no package source changed. The pilot depends on prefix re-solves coinciding.

### E1. Does the exploitation picture generalize? (half a day; tests H1)

- Run `diag_burst.py` on PushSphere2d 0:6, fingers 0:6, AllegroBallTableHard 0:4, PushBox2d 0:6 (`MU0=0.1`) and knob 0:6 (`MU0=0.1`).
- For each seed record: the iteration of the best true goal in arm `A`, the ratio true/plan at iterations 21, 41 and 61, and the same ratio in arm `roll001`.
- Supports H1: on the first three tasks the true goal turns up while the plan falls on ≥ 2/3 of seeds, and `roll001` keeps true/plan within 0.75–1.25.
- Expected on PushBox2d and knob (D5): the ratio stays far from 1 in `roll001` as well. That is the input to E7, not a failure of H1.
- If the true goal follows the plan for 100 iterations on a task: T's test will be idle there and the task should run as one long excursion. Record it and go on.

### E2. Resumable solve (one day; tests H2; gate)

- Build §4.2. Unit checks, fingers-hard seed 0, deterministic ops:
  - (a) `start(20)` equals `solve(max_iter=20)` in `x`, `w` to 1e-12;
  - (b) `start(5)` + 3 × `resume(5)` equals `start(20)` in `x`, `w`, `y`, `zL`, `mu` to 1e-10;
  - (c) the same from a start that enters restoration within 20 iterations (seeds whose R history shows `restoration_failed`: 4 and 6);
  - (d) `resume(..., relin=True)` with unchanged parameters equals `resume(...)` up to the filter reset: same iterate after 1 iteration, and no restoration entry within 5.
- Measure, alone on the GPU: compile time of `start` and `resume`; time of `resume(5)`; time of one true rollout and one retraction at N = 200.
- Pass: (a)–(c) hold. If (c) fails only in restoration, see F2.

### E3. T on the resumable solve (half a day; tests H3)

- `trust_ratio_rs.py` on fingers-hard 0:24 and PushSphere2d 0:10, deterministic ops.
- Pass: same excursion ends as the pilot rows on every seed.
- Then two runs with default flags for the rate: expect 24, 24 and 10, 10 within the usual ±.

### E4. Wall time (half a day; tests H4)

- R (`c1_accept.py ... R1c` flags) and T back to back on fingers-hard 0:24, alone on the GPU, warm caches, two rounds.
- Report median, p90 and max seconds per seed, and the split of T's time into solver iterations, true rollouts and retractions.
- Arithmetic to check against: R spends one true rollout and one retraction per 20 iterations; T with m = 5 spends one true rollout per 5. PRINCIPLES.md §5 gives 20–50 ms per 100 rollout steps, so at N = 200 a rollout may cost as much as 2–4 iterations. T at m = 5 is therefore expected to be slower per iteration than R.
- Cadence variants to time if the default misses H4: m = 10; first check at iteration 10 then every 5; checks every 10 at levels above `sm_min` and every 5 at `sm_min`.
- Pass: some cadence gives ≤ 1.2× R's median with ≥ 23/24.

### E5. Sensitivity to T's own parameters (one day; tests H5)

- One parameter at a time around the default (m 5, η 0.25, τ 0.05, S 4, σ 0.1), fingers-hard 0:24 and PushSphere2d 0:10, one run each; repeat any arm that loses ≥ 2 seeds.
- Also `--guard 0` on both tasks (pilot: PushSphere2d 8/10) to confirm the guard is needed after the change of solver path.
- Report a table of `true_ok`, median iterations and median iterations to 0.01 per arm.
- The comparison that matters: R's own knob k moved by 2.5× loses 3 seeds and doubles the iterations. T's parameters should each tolerate a 2× change.

### E6. Wider tasks with one setting (one day; tests H6, H7)

- T with the E5 defaults on fingers, PushSphere2dHard, AllegroBallTableHard, PushMultiSphere2d. Compare with R's rows in `c1_recipe.jsonl`.
- T from `--eps0 10` on fingers-hard, fingers, PushSphere2d, AllegroBallTableHard. Compare with R10 (`R1e_l10` rows: 24, 24, 9, 9).
- Held out, expected to fail before the test can act (they fail in R for reasons T does not address): PushCircularKnob 0:3, FingerCircularKnob, AllegroBallTiltLargeC 0:3. Run once to record what the excursion ends look like there; do not tune on them.

### E7. Feedback retraction (two days; tests H8)

- Implement §4.3 in `trust_ratio_rs.py` (reuse `lqr_project` and `closed_loop` from `c1_accept.py`).
- Arms on PushBox2d 0:6 and knob 0:20, μ₀ = 0.1, two runs each:
  - T as is (expected to end in repeated first-checkpoint mistrust at `sm_min`);
  - T with the switch of §4.3;
  - T with the feedback retraction on from the start (control; R's equivalent is 6/6 and 10–14/20).
- Regression: T with the switch on fingers-hard 0:24 and PushSphere2d 0:10. Record how often the switch fires; H8 expects never before `r* < 0.01` on fingers-hard.
- For knob, also `--eps0 10` (R needs the ladder from 10 for 14–15/20).
- Baselines: R + projection PushBox2d 6, 6; knob 10 (smoothing ≤ 1), 14, 14 (ladder from 10), 15 (R10).

### E8. Goal multiplier (one day; tests H9)

- §4.4 on fingers-hard 0:24, fingers 0:24, PushSphere2d 0:10, two runs; compare with the boost arm of E3.
- Also the control with neither boost nor multiplier (R without boost: 21, 20 with misses at 0.0100–0.0116).
- Log per update: `‖e_plan‖`, `‖ν‖`, the sign pattern of `e_plan`, `r*` before and after.

### E9. Faster escalation (half a day; tests H10)

- `--sigma 0.001`, `--eager 0.25`, and both, on fingers-hard 0:24, two runs each; then the best arm on fingers and PushSphere2d.
- Watch for the failure mode that needs a way back up: an excursion at 0.001 right after a weak first improvement that stalls without improving. Count those. If they occur on ≥ 3 seeds, test the two-way rule of F5.

### E10. Is the retraction needed? (one day; tests H11)

- Arm "in place": on mistrust, do not retract. Call `resume(..., relin=True)` on the same `State` with the next smoothing (and the post-acceptance barrier floor), continue the same excursion budget. The incumbent is still tracked by true rollouts, and a return to it (retraction) happens only after two consecutive excursion ends without improvement.
- Fingers-hard 0:24 and PushSphere2d 0:10, two runs, against E3.
- Either outcome is useful. If in place is worse, the rollout retraction is confirmed as part of the method (§1.2 points that way: 2 of 6 seeds much worse without it). If it is as good, §4.6 becomes a complete in-solver algorithm with no restarts.

### E11. Where the time goes (half a day; tests H14; do before any speed work)

- Alone on the GPU, warm caches, fingers-hard 0:6 and AllegroBallTableHard 0:4, R and T (on the resumable solve).
- Time separately, with `jax.block_until_ready` around each: solver iterations (per iteration, at smoothing 1 and at 0.001), true rollout, retraction, the NumPy conversions, the objective evaluation, the first seed's cache load.
- Also `followup/scripts/iterprof.py` on one N = 200 fingers solve for the split into linearization, line search and KKT.
- Output: one table of milliseconds per component and its share of the 54 ms. It decides the order of E13 and E14.

### E12. Stop rule (one hour; tests H12)

- No new runs are needed for the estimate: replay the saved histories with `stop_tol` ∈ {0.01, 0.005, 0.003, 0.001} and with "one more excursion after `r < 0.01`" (the table of §1.4 is the first pass).
- Then run the chosen rule once on fingers-hard and PushSphere2d to confirm the replay, and report the distribution of the final `r`.
- This is a decision for the user as much as a test: it trades final precision for time, and `true_ok` is unaffected.

### E13. Cheaper iterations (one day; tests H13)

- B1: T with `hess=[0,0,0]` in every excursion after the first improvement, two runs on fingers-hard; then the gate set.
- Control arms: `[0,0,0]` from the start (expected to hurt discovery), and `[0,0,0]` only at `sm_min`.
- Log the steering diagnostic on PushSphere2d (alignment cosine of `HANDOFF.md` E3b) in the control arm, to see whether the discovery excursion really needs the curvature.
- B2 (warm start) on top of the winner, one timing pair.

### E14. Overhead (one day; only if E11 gives ≥ 15% outside the solver)

- C2 and C3 in `trust_ratio_rs.py`. Unit check: identical rows to E3 under deterministic ops (these options must not change any value).
- Timing pair against E4's best cadence.

### E15. Combination and gate (one day)

- Apply the surviving options one at a time, in the order of measured gain, on top of the current best.
- **Gate set:** fingers-hard 0:24, fingers 0:24, PushSphere2d 0:10, AllegroBallTableHard 0:10, PushBox2d 0:6 (μ₀ 0.1, with the retraction of E7), knob 0:10 (same).
- **An option is adopted only if**, in two runs: fingers-hard ≥ 23/24 in both; no task of the set loses ≥ 2 seeds against the reference in both; median seconds per seed (alone on the GPU) improves by ≥ 10% on fingers-hard and is not worse on any other task.
- Report the final recipe against R and against WVCP S2 in one back-to-back session (`HANDOFF.md` §10.8 format).

## 6. Fallbacks

**F0. Speed options.**

- B1 loses seeds: restrict Gauss-Newton to `sm_min`; if it still loses seeds, drop it. Do not trade solve rate for it.
- E11 shows the solver iterations are ≥ 85% of the time: skip group C; the remaining levers are A1, A3 and B1.
- A3 loses seeds: add the one upward move of F5 and retest; if still worse, keep the trust test at coarse levels.
- A1 is not acceptable to the user (the margin is wanted): use A5 with a tighter target, "stop at 0.003 or after two escalation steps past 0.01, whichever comes first", which bounds the 8/24 seeds that never reach 0.001.
- Nothing in B or C passes the gate: the speed result is A1 + A2 alone, which the saved histories already put at roughly half of R's iterations.

**F1. E1 shows no exploitation on a task.** T degenerates there to one long excursion ended by stall, which is the old one-phase solve. Nothing to fix; report the task as one where the smoothed model is already faithful, and check that T's result equals a plain 100-iteration phase at that smoothing.

**F2. The resumable solve is not exact (E2 fails).**

1. If only restoration is affected: end a chunk early when the solver is in restoration (`S.mode == 1`) by resuming in steps of 1 until it leaves, then checkpoint. Excursions that end inside restoration count as stall.
2. If the plain path differs: diff the two `State`s field by field after the first resumed iteration (`jax.tree.map` over the NamedTuples) to find the field that `_check_orig` or `_record` changes on exit; restore it in `resume`.
3. If it cannot be made exact in a day: use chunked fresh solves (each chunk a new `solve` from the previous iterate with `mu_init` set to the previous chunk's final barrier, read from `S.cur.mu`). This is a different inner path from R's bursts (duals are re-estimated by least squares each chunk), so rerun E3's rate comparison rather than its equivalence test. Evidence that it may be acceptable: R restarted from the iterate gives 22/24.
4. Last resort: keep the prefix emulation for the rule experiments (E5, E6, E9 need only iteration counts) and go straight to §4.6 for wall time.

**F3. T is slower than R in wall time with every cadence (H4 fails).**

1. Evaluate the true rollout on a coarser cadence than the plan goal: the plan goal is free at every chunk, so trigger a true rollout only when the plan sets a record (`P − p > τ P`). The test is unchanged; rollouts drop to the number of plan records.
2. Run the true rollout in float32 for the test only, and re-evaluate the accepted incumbent in float64 (the incumbent's `r*` must stay exact).
3. Move the test into the solver (§4.6), which removes the host round trip.
4. If none reaches 1.2×: keep R as the recipe and take from T what is free: the ladder `1,0.001` (84 iterations) and the explanation of k.

**F4. T is sensitive to a parameter after all (H5 fails).**

- If the sensitive one is η or τ: the increment test is too noisy at small goal errors. Compare absolute changes against a floor tied to the stop tolerance (`P − p > max(τ P, stop_tol / 2)`), which removes the tests that fire on noise near convergence.
- If it is S: replace the count by a time-free rule, "stall when the plan's best over the last S checkpoints improved by less than τ in total".
- If it is m: the test is aliasing with the solver's own non-monotone iterates. Use the best plan goal within each chunk (read from the trace column of the objective is not enough; store the per-iteration terminal state cost in the chunk loop by resuming in steps of 1 for the plan goal only, which costs no rollouts).

**F5. Monotone escalation is not enough (E6 from smoothing 10, or E9, loses seeds).**

- Add one upward move: an excursion that ends in stall without any improvement, at a level below the highest level that has produced an improvement, goes back to that level once. This is R's "back to the last accepted level", restricted to the case where the fine model is blind.
- If discovery fails at the starting level (no improvement before stall at `sm0`): escalate down as now, but keep the discovery barrier, which is what R10's working fix does.

**F6. The feedback-retraction switch does not deliver (H8 fails).**

1. If knob stays ≤ 10/20: the misses are far misses from the wrong side of the knob (`HANDOFF.md` §10.7 item 2), which is a discovery problem. Test `--eps0 10` and `--eps0 100` with the switch; the wide-smoothing discovery is what gives 18/20 in R.
2. If the switch fires on fingers-hard and costs seeds: make it reversible (drop back to the open-loop retraction after two excursions in which the open-loop candidate was the better one).
3. If neither: keep the projection as a per-task option, as in R, and state that T does not unify the two task families.

**F7. The multiplier oscillates or does nothing (H9 fails).** Use the standard penalty rule instead: on a stall at `sm_min` with `r*` not reduced by half since the last update, multiply the terminal weight by 10. This is the boost with a principled trigger and no threshold on `r*`.

**F8. Nothing beats R on any axis.** The outcome is then: R stays; its burst length and restart are explained (§2); the ladder can be shortened to two levels. Record the E4–E6 tables in `HANDOFF.md` §10 and stop.

## 7. Pitfalls already paid for

- **Discovery lag.** Never apply the trust test before the true law has responded. Without the guard PushSphere2d loses 2 of 10.
- **Start from the rollout, not from a held state.** A held state with zero forces is not feasible and costs 1.6–4× in true goal after 20 iterations.
- **Compare records, not consecutive checkpoints.** The plan goal is not monotone at fine smoothing. The first version of the test compared consecutive values and spent 56 iterations in an excursion that should have stalled at 21.
- **Prefix emulation needs deterministic ops.** Without them the prefixes are different runs.
- **`pkill -f <script>` from the tool shell kills the shell itself** when the pattern appears in its own command line. Use a bracketed pattern (`trust_rati[o]`).
- **Several jobs on the GPU slow each other by more than their count** (the solver is launch-bound). R's 24 seeds took over 40 minutes with four other jobs, against 190 s alone.
- **Status is never a success signal**, and an iterate can reach the goal through an unconverged constraint (`HANDOFF.md` §7). T's plan goal is used only as a predicted decrease, never as a result.
- **`IpPasSolver` arrays are sized by the compiled `max_iter`.** Total iterations of one resumed solve must stay within it.
- From `HANDOFF.md` §7, still valid: stop tolerance 10× tighter than the success tolerance; one job at a time for timing; rates over two runs.

## 8. What is not known

- Whether §1.1 and §1.2 hold beyond six fingers-hard seeds (E1).
- T's wall time (E4). The pilot measured iterations only.
- How R's 54 ms per iteration splits between the solver and the work around it (E11), and the solver's own time per iteration at N = 200.
- Whether dynamics curvature can be dropped after discovery on fingers-type tasks (E13). The only evidence is from Allegro windows.
- Whether a resumed solve is exact through restoration (E2).
- Why the first excursion ends at 21 so uniformly: a property of this task, or of the barrier jump to the discovery floor in the first iterations. `record_trace` is off in the wrapper's solver options, so the barrier path inside a burst was not seen. Turn it on in a standalone solver when looking at this.
- Whether T does anything for the μ₀ dependence (knob 0.1, fingers 1e-3). It is not expected to: T takes R's barrier settings as given.
- Whether the plan's goal decrease is the right "predicted" quantity. It ignores the running cost. If E5 shows noise-driven ends near convergence, try the plan's full objective decrease against the true objective decrease (`lms.objective`).
- Whether the multiplier of §4.4 is stable with inner solves that are never converged.

## 9. File map

| Path | What |
|---|---|
| `scripts/trust_ratio.py` | Recipe T with prefix-emulated checkpoints; all flags of §4.1 |
| `scripts/diag_burst.py` | Per-iteration reads of R's first two bursts and the restart variants (§1.1, §1.2); env `MU0` |
| `scripts/js_lms.py` | True-residual LMS (negative result of §1.4); env `ARMS`, `MU0` |
| `scripts/c1_accept.py` | Recipe R; source of `lqr_project` and `closed_loop` for §4.3 |
| `results/trust_ratio/t_fh.jsonl` | T on fingers-hard 0:24 (label `T`; ignore `T2`) |
| `results/trust_ratio/t_ps_guard.jsonl`, `t_ps_noguard.jsonl` | T on PushSphere2d 0:10 with and without the discovery guard |
| `results/trust_ratio/diag_burst_fh.jsonl` | Rows behind §1.1 and §1.2 (arms `A`, `Ah`, `B.*`) |
| `results/trust_ratio/r_ladder_variants.jsonl` | R with ladders `1,0.01,0.001` (`L1_001`) and `1,0.001` (`L1_0001`) |
| `results/trust_ratio/js_fh_partial.log` | Output of the stopped true-residual run (seeds 0 and part of 1) |
| `results/c1_recipe.jsonl` | R's rows used as baselines (`R1c`, `R1c_det`, `R1c_k10`, `R1c_k50`, `R1e_l10`, knob and PushBox2d arms) |
| `../../trajopt/_src/fatrop_ref/ippas.py` | `_solve_impl` (loop to copy for §4.2), `_check_orig`, `_ls_reset`, `_record`, `stop_fn` hook (§4.6) |
| `../../examples/methods/ippas_lifted_multiple_shooting.py` | Wrapper; `_make_stop_fn` has the in-loop true rollout |
| To write | `scripts/ippas_resume.py`, `scripts/trust_ratio_rs.py` |

## 10. Results (2026-11-22, third session)

All runs on an otherwise idle GPU, one job at a time (`scripts/tq.sh` queues), default XLA flags unless "deterministic" is stated. Rows: `results/trust_ratio/*.jsonl`; `python scripts/sum_t.py <file>` prints every table below (median seconds per seed; the first seed of every run also pays 10–18 s of cache loading, so totals overstate cost and medians are the fair number).

### 10.1 Summary

- **New default recipe "F5"** (recipe R + true-law rollouts on the CPU + k = 10 + stop at 0.003 + at most 2 bursts after the first r < 0.01 + discovery ends only on a ≥ 10 % true-goal gain; `scripts/run_recipe.sh <Task> <a:b> <out> fast`). Gate set (90 seeds), **two runs: 89/90 and 89/90** (R: 90/90). Median seconds per seed against R in the same session: fingers-hard **1.24 vs 5.35**, fingers 0.57 vs 1.45, PushSphere2dHard 0.48 vs 1.13, AllegroBallTableHard 0.89 vs 1.93, PushBox2d (+projection) 1.0 vs 3.84, PushSphere2d 0.77 vs 0.75, PushMultiSphere2d 1.0 vs 1.09. Against WVCP S2 on fingers-hard (§10.8 of `HANDOFF.md`, 18.3 s): ~15× by median. The one miss is fingers-hard seed 14 in both runs (0.024).
- **Knob:** the wide-smoothing discovery arm with CPU rollouts and the stop rule ("KVf") gives **18/20 in two runs at 2.2 s median**, against R10 + projection 15/20 at 11.0 s. Largest smoothing 100.
- **The biggest single speedup was not in the plan:** a true-law rollout costs ~120 ms on the GPU and 10–17 ms on the CPU (launch-bound GPU). In R, rollouts and retractions were 45 % of wall time; on the CPU they are 7 % (R: 5.35 → 3.72 s median, same 24/24).
- **Recipe T** on the resumable solve reproduces the pilot (E3) and is within 1.16× of R in wall time once rollouts are on the CPU (H4 passes), but it never beats the R-based recipes, and with the TVLQR switch it does not unify the pushing tasks (E7: knob 13–14/20, PushBox2d 3–4/6). T is not recommended as the default.
- Held-out tasks stay unsolved with F (PushCircularKnob 0/3, FingerCircularKnob 0/1, AllegroBallTiltLargeC 0/3), as expected.

### 10.2 Verdicts

| | Hypothesis | Outcome |
|---|---|---|
| H2 | Resumable solve is exact | **Yes, bit for bit** (diff 0.0 in x, w, y, zL, μ; 21 and 61 iterations in chunks of 5; seeds 0, 4, 6; deterministic ops). Implemented as a pause, not a MAX_ITER resume (§10.3) |
| H3 | Resumable T reproduces the pilot | **Yes:** fingers-hard 23/24 identical excursion ends, PushSphere2d 10/10. The one difference (seed 1) is a pilot prefix solve that ended at iteration 20; both runs 24/24 |
| H4 | T's wall time ≤ 1.2× R | **Yes with CPU rollouts** (4.31 vs 3.72 s, 1.16×); 2.0× with GPU rollouts (10.5 vs 5.35 s) |
| H8 | Feedback-retraction switch fixes pushing tasks for T | **No.** Knob 13/20 (switch), 14/20 (always on); PushBox2d 3/6, 4/6. R-based recipes: 18/20 and 6/6 |
| H12 | Stopping earlier cuts ≥ 35 % of iterations | **Yes.** Stop at 0.003: R 105 → 63 median iterations, 3.72 → 1.94 s, 24/24; replay of all saved histories in `scripts/e12_replay.py` |
| H13 | Gauss-Newton dynamics after discovery cuts ≥ 25 % per iteration | **Partly.** 10 % per iteration (27.5 → 24.7 ms) plus fewer iterations on fingers-hard (R: 2.03 vs 3.72 s); slower on Allegro (1.05 vs 0.90 s in the k = 10 arms); not adopted |
| H14 | ≥ 30 % of wall time is outside the solver | **Yes, 45 %** (R, fingers-hard: solver 2.97 s, true rollouts 1.38 s, retractions 1.02 s, median). The solver itself is 28 ms/iteration, not 54 |
| H1, H5, H6, H7, H9, H10, H11 | | Not run (T's rule experiments). H10's "faster escalation" was tested in R instead (k = 10, §10.5) |

### 10.3 Resumable solve (E2, E3)

`scripts/ippas_resume.py`, class `Resumable(solver)`; `start(params, x, w, chunk_end, max_iter)`, `resume(params, S, chunk_end, relin=False)`, `paused(S)`. No package edit.

- The loop is the solver's own pass (`body` of `_solve_impl`, copied) plus one condition: skip the step once `S.it >= chunk_end` at a clean point (check done, nothing pending). Resuming takes exactly the step the uninterrupted loop would have taken, so every chunk runs the same compiled function and results are bit-identical.
- The plan's route (end on MAX_ITER, reset status on resume) is not exact inside restoration: `_check_resto` fails the restoration at `S.it >= S.max_iter`. Pausing avoids the MAX_ITER test altogether.
- A pause is also allowed inside restoration (default). With pauses in the original problem only, a restoration that never hands back ran to the 100-iteration cap (5 of 24 fingers-hard seeds, ~75 iterations each) where the pilot's prefix emulation had effectively counted a stall.
- `relin=True` (parameters changed) relinearizes and resets the original filter; with unchanged parameters the next iterate is identical.
- Compile: ~130 s the first time, ~40 s from the persistent cache on the next process (deterministic flags); the export cache of the normal `solve` is untouched.
- `scripts/e2_resume_unit.py`, `scripts/e3_compare.py`; rows `e3_det.jsonl` (`Trs_det`, `Trs_det2`).

### 10.4 Where the time goes (E11) and CPU rollouts

Fingers-hard 0:24, median seconds per seed (`e4.jsonl`):

| Arm | true_ok | Median | Solver | True rollouts | Retractions |
|---|---|---|---|---|---|
| R | 24 | 5.35 | 2.97 | 1.38 | 1.02 |
| R, rollouts on CPU (`--roll-cpu 1`) | 24 | **3.72** | 3.44 | 0.18 | 0.09 |
| T | 24 | 10.52 | 3.64 | 5.55 | 1.09 |
| T, rollouts on CPU | 24 | 4.31 | 3.40 | 0.65 | 0.09 |
| T, CPU, true rollout only on plan records (C3) | 24 | 4.54 | 3.72 | 0.49 | 0.11 |

- One true-law rollout at N = 200: 120 ms on the GPU, 10 ms on the CPU in the same process (inputs committed with `jax.device_put(..., jax.devices('cpu')[0])`). PushSphere2d 2.5 ms, Allegro 5 ms on the CPU.
- CPU and GPU rollouts agree to roundoff; along a full solve the paths drift as with non-deterministic ops. Both are float64 evaluations of the same true law.
- The whole solver on the CPU: 9 ms/iteration on PushSphere2d (≈ GPU), 350 ms/iteration on fingers-hard (5× slower than the GPU). The solver stays on the GPU.
- `--xla_gpu_deterministic_ops=true` makes the solver ~2× slower (T fingers-hard 16.9 vs 10.5 s with GPU rollouts). Never time with it.
- C3 (lazy rollouts) is not worth it once rollouts are cheap: it changes which checkpoints become candidates and costs iterations.

### 10.5 Fewer iterations on fingers-hard (E12, E13, A1, A3, A5)

Fingers-hard 0:24, all with CPU rollouts (`e13.jsonl`, `gate.jsonl`):

| Arm | true_ok | Median its | Median s | p90 s | Final goal max |
|---|---|---|---|---|---|
| R (CPU rollouts) | 24 | 105 | 3.72 | 8.9 | 0.0035 |
| + stop 0.003 | 24 | 63 | 1.94 | 8.4 | 0.0037 |
| + Gauss-Newton after first accept | 24 | 84 | 2.03 | 8.1 | 0.0084 |
| + k = 10 | 24 | 66 | 2.77 | 10.1 | 0.0069 |
| + k = 10 + stop 0.003 | 24 | 33 | 1.16 | 9.8 | 0.0064 |
| F4: stop 0.003 + post-ok 2 (k 20) | 24, 24 | 63 | 1.97 | 4.6–5.9 | 0.0053–0.0070 |
| F5: k 10 + stop 0.003 + post-ok 2 + disc-frac 0.1 + kmin 2 | 23, 23 | 33 | 1.24 | 4.4 | 0.020–0.024 (seed 14) |
| T, stop 0.003 | 24 | 66.5 | 2.67 | 6.4 | 0.0067 |
| T, Gauss-Newton after first improvement | 24 | 103.5 | 3.45 | 6.7 | 0.0017 |

- Stop rule: `r` is the exact true-law metric of the returned plan, so a looser stop cannot change `true_ok`; it only lowers final precision (median final goal 0.0014–0.002 instead of 0.0008).
- Seeds that pass 0.01 and then creep (2–5 % per burst at smoothing 0.001) are the tail; `--post-ok 2` (at most two bursts after the first r < 0.01) bounds them (A5).
- Three pitfalls of k = 10 found on the gate set, each fixed by a flag:
  1. **Weak first accept** (PushSphere2d seed 5: 0.234 → 0.228; PushBox2d seed 4: 0.6231 → 0.6223). Any improvement ends discovery (barrier floor 1e-2 → 1e-4, ladder down), and a 10-iteration first burst often improves by < 3 %. `--disc-frac 0.1`: while k < 40, the first accept needs a 10 % true-goal decrease; otherwise discovery continues from the iterate with doubled k. First-burst gains on fingers are ≥ 20 %, so the rule costs nothing there (0.25 doubled fingers' median: 22 → 43 its).
  2. **k-halving floor.** Rejects halve k and the run stops at k < `kmin` = 5; from k = 10 that is one halving (R had two). Knob and fingers-hard seeds stopped at 94–194 of 250 iterations. `--kmin 2`.
  3. Fingers-hard seed 14 fails with every k = 10 variant that has the discovery rule (0.021–0.039), and succeeds with k = 20 and with k = 10 without the rule. Not tuned further.

### 10.6 Gate set (E15)

Median seconds per seed; counts per run (`gate.jsonl`):

| Task | R | F5 (two runs) | F4 (two runs) | F3 = F5 with disc-frac 0.25 (two runs) |
|---|---|---|---|---|
| Fingers-hard (24) | 24 · 5.35 | **23, 23 · 1.24** | 24, 24 · 1.97 | 23, 23 · 1.21 |
| Fingers (24) | 24 · 1.45 | **24, 24 · 0.57** | 24, 24 · 0.94 | 24, 24 · 0.95 |
| PushSphere2d (10) | 10 · 0.75 | **10, 10 · 0.77** | 10, 10 · 0.46 | 10, 10 · 0.72 |
| PushSphere2dHard (10) | 10 · 1.13 | **10, 10 · 0.48** | 9, 9 · 0.66 | 10, 10 · 0.45 |
| AllegroBallTableHard (10) | 10 · 1.93 | **10, 10 · 0.89** | 10, 9 · 1.64 | 10, 10 · 0.86 |
| PushMultiSphere2d (6) | 6 · 1.09 | **6, 6 · 1.0** | 6, 6 · 0.61 | 6, 6 · 0.93 |
| PushBox2d (6, μ₀ 0.1, projection) | 6 · 3.84 | **6, 6 · 1.0** | 6, 6 · 1.41 | 6, 6 · 0.81 |
| Total (90 seeds) | 90 | **89, 89** | 89, 88 | 89, 89 |

- F5 passes the gate of E15 against R: fingers-hard ≥ 23/24 in both runs, no task loses ≥ 2 seeds, fingers-hard median −77 %, no task slower beyond noise (PushSphere2d 0.75 → 0.77).
- The plain k = 10 variant without the discovery rule (F) loses PushSphere2d seed 5 and PushBox2d seed 4; with Gauss-Newton (Fg) it is fastest on fingers (0.49 s) but loses the same PushSphere2d seed.

### 10.7 Knob and the pushing tasks

| Knob arm (20 seeds, μ₀ 0.1) | true_ok | Median s | Largest smoothing |
|---|---|---|---|
| R10 + projection (`R10p`) | 15 | 11.0 | 10 |
| same, CPU rollouts (`R10pc`) | 15 | 2.71 | 10 |
| same + stop 0.003 + post-ok 2, k 20 (`F4k`) | 15 | 2.28 | 10 |
| same with F's k 10 (`F10p`, `F310pa/b`) | 11, 12, 12 | 1.2–1.7 | 10 |
| Wide discovery (100, then 10) + projection + k 50 (`KV`) | 18 | 2.87 | 100 |
| **same + CPU rollouts + stop 0.003 + post-ok 2 (`KVf`, `KVfb`)** | **18, 18** | **2.23** | 100 |
| T + feedback-retraction switch, from smoothing 10 (`Tsw`, `e7.jsonl`) | 13 | 1.69 | 10 |
| T + feedback retraction always on (`Ton`) | 14 | 1.67 | 10 |

- k = 10 hurts knob: 400-step pushing bursts need more than 10 iterations. The knob entry of `run_recipe.sh` is KVf.
- E7 on PushBox2d: T + switch 3/6, T always on 4/6 (R-based with projection: 6/6). The switch fired on 8/20 knob and 5/6 PushBox2d seeds. Excursion ends there are mostly mistrust (98 of 132), as D5 predicted: the plan/true gap on pushing tasks is open-loop sensitivity, which the trust test can detect but not fix.

### 10.8 Recommended use

```bash
scripts/run_recipe.sh <Task> <a:b> <out.jsonl> fast   # F5 (default); "safe" = F4 (k 20)
```

- Fingers, sphere, Allegro-table and multi-sphere tasks: F5 (μ₀ 1e-3). PushBox2d: F5 + `--project lqr`, μ₀ 0.1. PushSquareKnobTable: KVf.
- If the last seed matters more than ~35 % of fingers-hard time: F4 (`safe`) got 24/24 twice on fingers-hard but loses PushSphere2dHard seed 2 (a creeping near miss at 0.02) and one Allegro seed in one run.
- Every recipe returns an exact true-law open-loop trajectory; success is judged on it.

### 10.9 Pitfalls added

- Rollouts on the GPU are expensive (120 ms at N = 200); judge candidates on the CPU.
- Deterministic XLA flags double the solver time; use them only for equivalence tests.
- With `--k 10`, set `--kmin 2` and `--disc-frac 0.1` (§10.5).
- `pkill -f 'spec_q[56]'` from the tool shell killed the shell, as the plan warned; kill by PID.
- The first seed of every process pays 10–18 s of cache loading (40–130 s for the resumable solver's first compile); compare medians, not totals.

### 10.10 What to do next

1. Move the CPU rollouts into the other recipes that verify by rollout (WVCP's inner verification, `_make_stop_fn` in the wrapper): the same 7–12× applies.
2. Fingers-hard seed 14 under k = 10: the failure is after discovery (rejects at smoothing 0.01, then k-halving at 0.1). A k that returns to 20 after rejects, instead of halving from 10, is the obvious test.
3. The circular knobs, Allegro tilt and the jar still need windows (WVCP). F's per-iteration speed makes it a candidate for the inner solver of WVCP windows (HANDOFF.md §10.7 item 1).
4. T's own rule experiments (E5, E6, E9, E10) were not run; with F5 available they matter only for the principled-algorithm question, not for speed.

### 10.11 New files

| Path | What |
|---|---|
| `scripts/ippas_resume.py` | Resumable IP-PAS solve (pause/resume, bit-exact) |
| `scripts/trust_ratio_rs.py` | Recipe T on the resumable solve; `--roll-cpu`, `--lazy`, `--hess-after`, `--hess-min`, `--post-ok`, `--project off\|switch\|on`, `--goal boost\|mult`, `--up`, `--m-top`, `--off` |
| `scripts/c1_accept.py` (extended) | New flags `--roll-cpu`, `--hess-after`, `--post-ok`, `--disc-frac`; rows now carry a `timing` split |
| `scripts/run_recipe.sh` | Recommended recipe per task class (`fast` = F5, `safe` = F4) |
| `scripts/e2_resume_unit.py`, `scripts/e3_compare.py`, `scripts/e12_replay.py`, `scripts/sum_t.py`, `scripts/tq.sh` | E2 unit checks, E3 comparison, stop-rule replay, summary tables, job queue |
| `results/trust_ratio/e3_det.jsonl` | E3 (deterministic) |
| `results/trust_ratio/e4.jsonl`, `e13.jsonl` | Timing split and speed arms on fingers-hard |
| `results/trust_ratio/gate.jsonl` | Gate set: R, F, Fg, F2a, F3a/b, F4/F4b, F5/F5b, knob arms (R10p, R10pc, F4k, F10p, F310pa/b, KV, KVf, KVfb) |
| `results/trust_ratio/e7.jsonl` | T + feedback retraction on knob and PushBox2d |
| `results/trust_ratio/heldout.jsonl` | F3 on PushCircularKnob, FingerCircularKnob, AllegroBallTiltLargeC |
| `results/trust_ratio/e4_contaminated.jsonl` | Discarded (overlapped a CPU test); kept for the record only |

## 11. A unified formulation? Solver traces, failed single-solve homotopies, and PIP (2026-11-22, fourth session)

Question: is there a simpler, unified solver/formulation/story that recovers F5's rates and times without bursts and annealing schedules? Scripts: `scripts/homotopy.py` (single-solve homotopy and in-place projection, per-checkpoint traces), `scripts/pip.py` (PIP), `scripts/htrace.py` (trace viewer). Rows: `results/homotopy/*.jsonl`.

### 11.1 What the solver traces show

Per-5-iteration traces of single IP-PAS solves on fingers-hard (seeds 0–5): barrier μ, the lifted consistency residual (‖c_h‖∞, force units), dynamics defect, step length, plan goal and true goal (`h_diag.jsonl`, `h_proj.jsonl`, `h_tmax.jsonl`).

- **IP-PAS never solves a barrier subproblem here.** In all 78 diagnostic solves (σ fixed or coupled to μ, μ free or floored, filter ceiling θ_max ∈ {1, 10, 100, 10⁴}·max(1, θ₀), with and without projections) μ never changes within 100–150 iterations.
- **Its iterates are far infeasible.** From an exactly feasible start the consistency residual reaches 1–20 within 10 iterations and stays there; the plan goal falls by violating the contact law (virtual forces), while the true goal of the same controls oscillates (0.02–0.4). With μ = 1e-2 from the start the solve is stuck after one step (α ≈ 0 for 90 iterations, restoration at 45).
- **R's "discovery barrier" is a no-op on fingers-hard** (μ_init 1e-3 < floor 1e-2, and the floor is only applied at a barrier update, which never happens). On PushSphere2d, where the do-nothing start is stationary, the first update raises μ to 1e-2: that is the contact attraction R relies on there.

Consequence: the lifted IP is a *proposal generator* (its infeasible path, with forces as free variables, is what finds contact), not a convergent solver. R's components are then: rollout = exact feasibility restoration (projection onto the simulated-trajectory manifold); true-law acceptance = merit test; ladder = fidelity refinement; burst length = trust radius in iterations. R is an instance of **multi-fidelity trust-region model management** (Alexandrov, Dennis, Lewis, Torczon 1998; inexact-evaluation trust regions, Conn–Gould–Toint ch. 10, Kouri et al. 2014) with the smoothed lifted NLP as the low-fidelity model. The "smoothing-1 exploitation" of §1.1 is mostly this infeasible drift.

### 11.2 Single-solve homotopies that do not work (fingers-hard 0:6)

| Arm | Solved | Why |
|---|---|---|
| σ tied to μ (σ = μ/μ_ref), one solve | 1/6 | μ never moves, so σ never sharpens |
| same, filter ceiling θ_max factor 1 / 10 / 100 | 2 / 3 / 2 | still never converges (μ frozen) |
| one solve, projection by simulation every 5 / 10 / 20 its (always) | 1 / 1 / 3 | iterate is back at residual 0.2–60 within 5 its; no merit test |
| projection every 10 only if it improves the true goal | 4 | = R's acceptance, but σ stuck at 1 |

### 11.3 PIP: one interior-point solve with model management

One IP-PAS solve on the lifted NLP runs throughout (duals, barrier, filter persist; one compiled program). Every m = 5 iterations its controls are read out under the true law (CPU rollout; optionally also the TVLQR closed-loop read-out). Rules:

1. **Accept:** a read-out that beats the incumbent's true goal becomes the incumbent (no projection, the IP keeps exploring).
2. **On a stall** (no new incumbent for 20 iterations) the model is changed, and the accuracy test decides how: if the smoothing error at the incumbent, |J_σ(u*) − J_σmin(u*)| (planning law at σ vs at the finest smoothing), exceeds κ·r* (κ = 0.25), sharpen σ by 10; otherwise the surrogate's own optimum is the problem: terminal weight ×10 (at most twice). The incumbent's simulation is projected into the solve in place (exact restoration: primal replaced, slacks re-seated, filter rebuilt, multipliers and μ kept).
3. Stop at r* ≤ 0.003 or 250 iterations.

Barrier: μ_init 1e-3, floor 1e-2 (R's values; as noted, the floor acts only when the solve is stationary, i.e. it supplies contact attraction exactly when nothing moves). Knob: μ 0.1, σ₀ 10, TVLQR read-out.

Results (one run each, median seconds per seed; F5 from §10.6):

| Task | PIP3 | F5 |
|---|---|---|
| Fingers-hard (24) | 22 · 4.32 s (102 its) | 23, 23 · 1.24 s (33 its) |
| Fingers (24) | 24 · 0.70 | 24, 24 · 0.57 |
| PushSphere2d (10) | 10 · **0.47** | 10, 10 · 0.77 |
| PushSphere2dHard (10) | 10 · **0.43** | 10, 10 · 0.48 |
| AllegroBallTableHard (10) | 10 · 1.28 | 10, 10 · 0.89 |
| PushMultiSphere2d (6) | 6 · **0.40** | 6, 6 · 1.0 |
| PushBox2d (6) | 5 · 3.43 (TVLQR read-out) | 6, 6 · 1.0 (projection) |
| Total (90 seeds) | 87/90 | 89, 89 |
| Knob (20) | **18 · 1.76 s, largest smoothing 10** | KVf 18, 18 · 2.23 s (smoothing 100); R10 15 · 11 s |

How the rules were arrived at (each a single run on the gate tasks):

- Accuracy test against the **true** law (PIPn): Allegro 0/10. The true law has forces the planning law omits (joint limits), so the gap there is not a smoothing error and sharpening destroys discovery. Measuring only the smoothing error (planning law at σ vs σ_min) fixes the cause.
- Fixed barrier μ = 1e-3 (PIPn): PushSphere2d 0/10, PushMultiSphere2d 0/6 (the pusher never moves); μ_init 1e-3 with floor 1e-2 (PIP2): 9/10, 6/6.
- Accuracy test at every new incumbent (PIP2): Allegro 0/10 (it sharpens at iteration 5, before discovery); only on stalls (PIP3): 10/10.
- Patience 10 instead of 20: fingers-hard barely faster (3.7 s), PushSphere2d 4/10, PushMultiSphere2d 0/6. The patience is a real trade-off between fingers-hard speed and pusher discovery; F5 escapes it only with its discovery-specific rule (k doubling until a 10 % gain).

Why PIP3 is slow on fingers-hard: at σ = 1 the proposal stream keeps producing small new incumbents while its true goal swings by 10× (exploitation), so stalls, and thus sharpening, come late (iteration 50–60); after sharpening it finishes in ~15 iterations.

### 11.4 Verdict and the story

- **Story (supported by the traces):** contact-implicit planning here is a two-fidelity problem. The lifted, smoothed NLP is a cheap surrogate whose infeasible IP path proposes controls (forces are free, so contact can be found); exact simulation is both the projection onto feasible trajectories and the high-fidelity judge; smoothing is the surrogate's fidelity, refined when its error at the incumbent exceeds a fraction of the remaining goal. R, T, F5 and PIP are all instances; PIP is the one with no bursts, restarts, ladder or discovery switch (one solve, three rules, κ and a patience).
- **Performance:** PIP3 recovers 87/90 of the gate seeds (F5: 89) and knob 18/20 at smoothing ≤ 10; it is faster than F5 on the pushing tasks and 3.5× slower on fingers-hard. It does not dominate F5. F5 stays the fastest recipe on fingers-type tasks.
- **A single-solve homotopy (smoothing = barrier) is not possible with this solver**, because the solver never solves a barrier subproblem on these problems.

### 11.5 What would make it one solver

The missing piece is a solver whose iterates stay on the simulated-trajectory manifold, so that projection is part of every step rather than an outer loop: the feasibility-driven multiple-shooting family (FDDP, Mastalli et al. 2020; Gauss–Newton multiple shooting with nonlinear rollouts, Giftthaler et al. 2018), applied to the lifted contact variables. Each iteration: lifted KKT step (FATROP's Riccati already provides feedback gains), nonlinear rollout with gap contraction (u + α du + K δx, keeping (1 − α) of the consistency gap), Armijo on the true objective. With rollouts on the CPU (10 ms) the line search is cheap. Smoothing would be managed by the same accuracy test as PIP (smoothed-model-plus-true-rollout methods: Suh, Pang, Tedrake 2022; Pang et al. 2023; Le Lidec et al. 2024). This needs a new solver loop (the Riccati gains are internal to the KKT solve), so it was not attempted here.

Cheaper next tests within PIP: (1) a mistrust trigger (T's test on the read-out stream) to sharpen early on fingers-hard without shortening the pusher patience; (2) PIP with the TVLQR read-out on every task (it cannot steer the solve, only add candidates); (3) two runs per arm.

## 12. LFDDP (feasibility-driven DDP on the lifted variables) and general PIP speedups (2026-11-22, fifth session)

Scripts: `scripts/lfddp.py` (solver + driver), `scripts/pip.py` (new flags `--mistrust`, `--post-it`, `--async`). Rows: `results/homotopy/lf_warm.jsonl`, `gate_pip2.jsonl`; exploratory LFDDP rows were in the session scratchpad.

### 12.1 The solver

Same NLP as IP-PAS (LMS transcription, smoothing a runtime parameter). Iterate (X, U, CF) with dynamics gaps f̄ and consistency gaps h̄ = cf − Φ_σ(x, u).

- **Backward pass:** Riccati recursion. Because ∂h/∂cf = I, the force step is eliminated exactly, δcf = Φ_x δx + Φ_u δu − h̄, giving A = f_x + f_cf Φ_x, B = f_u + f_cf Φ_u, affine term f̄ − f_cf h̄. Control bounds by a projected-Newton box QP per stage; Levenberg–Marquardt on Q_uu. Gauss–Newton by default (`--curv 1`: lagged exact dynamics curvature).
- **Forward pass:** FDDP nonlinear rollout with gap contraction, û = u + αk + K(x̂ − x), ĉf = Φ_σ(x̂, û) + (1 − α)h̄, x̂′ = f(x̂, û, ĉf) − (1 − α)f̄. From a consistent start every iterate is an exact smoothed-law trajectory (plan = simulation; no plan/true exploitation gap from infeasibility). With gaps: merit cost + ν‖gaps‖₁. All step sizes in one batched rollout (`--batch-ls`).
- **Barrier = contact attraction.** The IP's log barrier on the lifted forces is kept, but on each contact's **normal force** (pyramidal: sum of its edges; elliptic: normal component), mapped through the linearized consistency (no second derivatives of the contact law). A barrier on every pyramid edge is undefined on consistent trajectories: sliding contacts carry exactly zero force on some edges (it produced NaNs after one step).
- **Model management** as PIP: true-law read-outs (open loop and with the DDP feedback gains); smoothing level solved (expected decrease < tol) or stalled → sharpen σ (and μ ×0.1) if the smoothing error at the incumbent > κ r*, else terminal weight ×10.
- Cost per iteration (fingers-hard): linearization 12 ms (GPU), backward 6 ms (CPU), line search 60–120 ms (CPU rollouts, 17 ms each), read-outs 20–40 ms.

### 12.2 Why the old ProxDDP likely failed (and how this relates)

The early ProxDDP (`mujodico-main/.../prox_ddp.py`, `proxddp_lifted_multiple_shooting.py`) handled dynamics + consistency as one implicit equality with proximal AL multipliers (infeasible iterates, like IP-PAS) and a smoothed log barrier on the lifted forces. On an infeasible iterate the barrier acts on the lifted variable itself: gradient μ/cf with cf ≈ σ/φ on the Hunt–Crossley tail, i.e. a push ≈ μφ/σ that **grows as the smoothing shrinks**; the consistency multiplier then drags the state toward contact. On consistent trajectories the same barrier acts through the law, μ∇log Φ ≈ μ∇φ/φ, **independent of σ** and bounded by geometry. That is the "IP magnifies the Hunt–Crossley law" hypothesis, quantified. Its parallel associative scan is not needed here (the CPU backward pass is 3–6 ms per iteration); per-stage recompiles are avoided by the runtime smoothing.

### 12.3 Results

Cold start (zero-control rollout, fingers-hard and PushSphere2d seeds 0–5, one run):

| Arm | PushSphere2d | Fingers-hard |
|---|---|---|
| no barrier | 0/6 (stationary at do-nothing) | – |
| barrier μ₀ 0.1 / 1e-2 / 1e-3 | **6 (0.5 s, ~22 its, no model change)** / 5 / 0 | 2 / 4 / 4 (6–60 s) |
| + lagged dynamics curvature (μ₀ 1e-3) | – | 1 (converges fast to poor σ = 1 plans) |

Too much attraction hurts fingers-hard, too little prevents pusher discovery, matching §12.2.

**Warm start: 20 lifted IP-PAS iterations (R's discovery settings), then LFDDP from the gapped iterate** (`--warm-ip 20 --batch-ls 1 --ro-every 2`; times include the IP phase; one run):

| Task | LFDDP warm | PIP4 | F5 |
|---|---|---|---|
| AllegroBallTableHard (10) | 10 · 0.98 s (4 FDDP its) | 10 · 1.25 | 10, 10 · 0.89 |
| PushSphere2dHard (10) | 10 · **0.37** (4) | 10 · 0.43 | 10, 10 · 0.48 |
| PushMultiSphere2d (6) | 6 · **0.35** (2) | 6 · 0.40 | 6, 6 · 1.0 |
| PushSphere2d (6) | 6 · **0.45** (6) | 10 · 0.58 | 10, 10 · 0.77 |
| PushBox2d (6) | **6 · 2.40, no projection** (52) | 5 · 2.76 (TVLQR read-out) | 6, 6 · 1.0 (projection) |
| Fingers (8) | 8 · 1.41 (13) | 24 · 0.68 | 24, 24 · 0.57 |
| Fingers-hard (6) | 6 (w/o read-out thinning, 15–22 s) / 5 (5.8 s) | 23/24 · 2.24 | 23, 23 · 1.24 |

- The two-phase structure is the one the traces predict: the infeasible lifted path explores (finds contact), the feasible solver converges. Cold LFDDP on fingers-hard: 4/6; warm: 6/6.
- PushBox2d needs no task-specific projection: the FDDP forward pass with its own Riccati gains is the projection (R needed the TVLQR option for 6/6).
- LFDDP is fastest on the pushing and Allegro tasks; on fingers / fingers-hard the feasible path needs 13–165 iterations at ~100 ms (CPU line search), an order of magnitude slower than F5.

Next steps for LFDDP speed: run the line-search rollouts in parallel across CPU cores (e.g. `pmap` over `--xla_force_host_platform_device_count` devices: five step sizes in ~17 ms instead of ~60), read out with the feedback rollout only, and a trust-region radius instead of the α grid. Fewer iterations on fingers needs a better model than Gauss–Newton; lagged curvature hurt.

### 12.4 General PIP speedups

| Change | Effect (gate set, one run) |
|---|---|
| **Ratio test on the read-out stream** (`--mistrust 1`: model change when the plan sets a record, the true law has responded, and the true decrease < 0.25 × the plan decrease) | **Fingers-hard 4.32 → 2.24 s, 22 → 23/24**; every other task unchanged (Allegro 10 · 1.25, PushSphere2d 10 · 0.58, PushMultiSphere2d 6 · 0.40, fingers 24 · 0.68, PushSphere2dHard 10 · 0.43, PushBox2d 5/6, knob 18/20 · 1.93). Total 88/90 (F5 89) |
| Stop 15 iterations after the first r* < 0.01 (`--post-it 15`) | negligible (most seeds hit 0.003 first) |
| Overlap the CPU read-out with the next GPU chunk (`--async 1`) | **slower** on every task (fingers-hard 2.86 s) and PushBox2d 3/6 (one-chunk lag); the device-to-host copy appears to wait for the in-flight chunk |

Where PIP's time goes (fingers-hard, PIP4): solver 30 ms/it (= the raw solver; chunked resumes cost < 1 ms/it), read-outs 5.6 ms/it, simulations 2.2 ms/it. Further speed must come from fewer iterations.

### 12.5 Current standings

- Fastest overall on fingers-type tasks: F5 (R-based). Fastest on pushing tasks and Allegro: warm LFDDP, then PIP4.
- Most unified: PIP4 (one solve, three rules) and warm LFDDP (IP exploration + feasible DDP, no task-specific projection).
- Recommended next experiment: LFDDP with the IP warm start replaced by PIP's own read-out-triggered hand-off (start FDDP from the IP iterate at the first mistrust/stall event instead of a fixed 20 iterations), plus the parallel line search; then two runs on the full gate set including knob.

## 13. LFDDP speedups and PIP→LFDDP on the full benchmark set (2026-11-22, sixth session)

Note: the gate set has **90** seeds (24 + 24 + 10 + 10 + 10 + 6 + 6); earlier totals labelled "/100" have been corrected (R 90/90, F5 89/90 twice, PIP3 87/90, PIP4 88/90).

New `lfddp.py` flags: `--lm` (step control), `--kscale`, `--sig-ddp`, `--mistrust --dwell`, `--warm none|fixed|pip`, `--handoff-from iterate|incumbent`, `--handoff-mucut`, `--ls seq|batch|par` / `--par-ls 1`, `--ro-every`, `--lin-dev cpu|gpu`. Rows: `results/lfddp/lf_steps*.jsonl`, `gate_pl.jsonl`, `gate_pl_fix.jsonl`.

### 13.1 Where LFDDP's time went (before)

Easy tasks (Allegro, PushMultiSphere2d, PushSphere2d/Hard, fingers): 2–14 FDDP iterations; the fixed 20-iteration IP warm start was 35–79 % of the time. Fingers-hard: 52–165 iterations; line search 48–62 %, read-outs 19–30 %. Only 3 % of accepted steps were full steps (62 % at α = 0.03, the grid floor), and iterations were spent at σ = 1 after the hand-off.

### 13.2 The six items (fingers-hard 0:6 unless noted; medians over seeds 1–5)

| Item | Result |
|---|---|
| 1. Step control: Levenberg–Marquardt regularization driven by the accepted step (×{0.25, 1, 3, 10, 30} for α = {1, 0.5, 0.25, 0.1, 0.03}) | **Iterations 72 → 42, median 7.7 → 4.0 s, full steps 2 % → 29 %**, same 5/6. The largest single gain. Scaling the feedback by α too (`--kscale 1`) is harmful (2/6): the full feedback is what makes long steps acceptable |
| 2. Hand off at σ = 0.1 + ratio test (`--sig-ddp 0.1 --mistrust 1`) | 5/6, mean time 9.9 → 7.7 s. Without a dwell the ratio test fires every 4–8 iterations and cascades boosts/sharpenings; `--dwell 10` is required |
| 3. Hand-off at PIP's first model-change event (`--warm pip`) | From the IP iterate 2/6, from the incumbent 3/6 at first (the in-FDDP ratio test cascaded, and the hand-off also cut μ); with dwell and no μ cut, 4/6 at 2.1 s median (12 FDDP iterations). On easy tasks the PIP phase often solves the task before any hand-off |
| 4. Fused read-outs (open loop + feedback in one call / two CPU devices) | 2 read-outs per check for the price of ~1.5; checking every 2nd accepted step halves the read-out share (12 vs 24–35 ms/it) |
| 5. Parallel line search (five step sizes dispatched concurrently on five CPU devices; `pmap` over CPU devices segfaults XLA's compiler on the SAP while-loops, so single-device calls are dispatched asynchronously) | **5 rollouts in 17 ms vs 49 ms sequential**; line search 31–34 ms/it vs 64 (vmap batch) and 119 (sequential) |
| 6. Linearization on the CPU for small problems | PushBox2d 1.03 → 0.76 s (transfers 3.4 → 0.2 ms/it) |

Per-iteration cost on fingers-hard after 1, 4, 5: linearization 10, backward 4, line search 31–34, read-outs 12–35, transfers 4–5 ms.

### 13.3 PIP→LFDDP, two runs on the full set

Settings: PIP phase (IP chunks of 5, true-law read-outs, ratio test, 20-iteration stall, cap 80) → at its first model-change event, PIP's decision (sharpen if the smoothing error at the incumbent > κ r*, else terminal ×10) and hand-off to LFDDP from the incumbent's simulation; LFDDP with LM step control, ratio test (dwell 10), parallel line search, read-outs every 2nd step; CPU linearization on the pushing tasks. Per-task barrier settings as before (fingers/Allegro μ₀ 1e-3; pushers 1e-2; PushBox2d and knob IP μ 0.1; knob σ₀ 10).

| Task | Run 1 | Run 2 | PIP4 | F5 |
|---|---|---|---|---|
| Fingers-hard (24) | 21 · 2.78 s | 19 · 2.59 s | 23 · 2.24 | 23, 23 · 1.24 |
| Fingers (24) | 24 · 0.69 | 24 · 0.67 | 24 · 0.68 | 24, 24 · 0.57 |
| PushSphere2d (10) | 10 · 0.43 | 10 · 0.46 | 10 · 0.58 | 10, 10 · 0.77 |
| PushSphere2dHard (10) | 10 · 0.39 | 10 · 0.39 | 10 · 0.43 | 10, 10 · 0.48 |
| AllegroBallTableHard (10) | 10 · 1.17 | 10 · 1.14 | 10 · 1.25 | 10, 10 · 0.89 |
| PushMultiSphere2d (6) | 6 · 0.40 | 6 · 0.40 | 6 · 0.40 | 6, 6 · 1.0 |
| PushBox2d (6) | 4 · 1.38 | 4 · 1.34 | 5 · 2.76 | 6, 6 · 1.0 |
| **Gate total (90)** | **85** | **83** | 88 | 89, 89 |
| Knob (20) | **18 · 1.09 s** | **18 · 1.09 s** | 18 · 1.93 | KVf 18, 18 · 2.23 |

- On fingers, Allegro, PushMultiSphere2d and PushSphere2dHard the PIP phase solves most seeds before any hand-off (median 0 FDDP iterations); LFDDP does the work on fingers-hard, PushBox2d, knob and PushSphere2d.
- Knob: 18/20 at 1.09 s in both runs, the fastest knob result so far (smoothing ≤ 10, no task-specific projection).
- Fingers-hard misses are near misses (0.0105–0.020) that end "exhausted" (model ladder used up) after 50–190 FDDP iterations; four boosts instead of two do not help (19/24). The converged feasible plans sit just above the success line; the cause (residual barrier pull at the finest level, or the smoothed/true gap at σ_min) is not yet isolated.
- PushBox2d misses are far (0.14–0.17) on the two seeds handed off late; handing off the IP iterate instead of the incumbent gives 5/6.

### 13.4 Verdict

- LFDDP's speed problems were mostly step control (item 1) and serial rollouts (item 5); together they cut fingers-hard per-iteration cost about 3× and iterations about 2×.
- PIP→LFDDP is the fastest method on knob and the pushing tasks and matches PIP elsewhere, but on fingers-hard (19–21/24) and PushBox2d (4/6) it is less reliable than PIP4 (23, 5) and F5 (23, 6). F5 stays the default; PIP→LFDDP is worth keeping for knob/pushing.
- Next: isolate the fingers-hard near misses (rerun the converged plans with μ → 0 at σ_min; compare smoothed vs true terminal error), and choose the hand-off source by task class or by the merit of both (IP iterate vs incumbent).

## 14. Fixes for the fingers-hard near misses and the PushBox2d misses; final two-run comparison (2026-11-22, seventh session)

Rows: `results/lfddp/diag_fh.jsonl` (diagnostics), `fix2.jsonl`, `fix3.jsonl`, `sp1.jsonl`, `auto.jsonl`, `final.jsonl`; table: `python scripts/final_table.py`.

### 14.1 Diagnosis

- **Fingers-hard near misses (PIP→LFDDP).** End-of-run diagnostics (`diag` field): on every miss the converged plan's goal under the planning law at the finest smoothing equals the true goal (0.0150 vs 0.0158, 0.0204 vs 0.0203, 0.0216 vs 0.0216), the barrier is negligible (μ 1e-5–1e-6), and the run ended "exhausted". Not model mismatch, not the barrier: the feasible solver converged to a **local minimum on the manifold of consistent trajectories** (a grasp that cannot rotate further without a regrasp). More terminal weight cannot fix it (four boosts: 19/24).
- **PushBox2d (both solvers), seed 4.** F5 solves it because its projection option restarts bursts from the incumbent's *true-law states*. PIP and LFDDP restarted from the smoothed-law simulation of the incumbent's controls, which on a long open-loop push drifts from the true trajectory. PIP4 additionally treated "no contact yet" stalls as a smoothing/terminal-weight problem (it spent its boosts while the incumbent stayed at 0.57–0.62 of the start value), and seed 3 stopped after exhausting its model ladder at iteration 80.

### 14.2 Fixes

| Solver | Fix | Effect |
|---|---|---|
| PIP→LFDDP | **Exploration cycle** (`--cycle 2`): when the feasible phase exhausts its model changes short of the goal, re-enter the lifted IP (PIP loop, ≤ 40 its) from the incumbent at the current smoothing and terminal weight, then hand back to LFDDP | Fingers-hard **19–21 → 24/24** (9 cycles over 24 seeds) |
| PIP→LFDDP | **True-state hand-off and restarts** (`--handoff-from true --restart true`): start FDDP from the incumbent's true-law states with smoothed-law forces (consistent per stage; FDDP closes the dynamics gaps with its feedback rollout) | PushBox2d **4 → 6/6** |
| PIP4 | **Widen before discovery** (`--widen 1`): a model change while the incumbent is still within 25 % of the start raises the barrier (×10 up to 0.1; then σ ×10 up to 10) instead of sharpening/boosting | PushBox2d seed 4 solved |
| PIP4 | **Fresh restart on exhaustion** (`--restart-exh 3`): instead of stopping, restart IP-PAS (new duals and barrier) from the incumbent's simulation at the current model (R's endgame) | PushBox2d seed 3 solved; fingers-hard 23–24/24 |

Did not work: true-state projection *inside the IP* (PIP4 PushBox2d 4/6: the interior point does not close dynamics gaps the way FDDP does); true-state hand-off on fingers-hard (21/24, 9.5 s); a measured automatic switch between the two restart points (|J_σ(sim(u*)) − r*| > κ r*; fingers-hard 15/24, PushBox2d 4/6). The restart point therefore stays a task-class setting (true states for long open-loop pushing), like R's projection option.

### 14.3 Speed experiments in this session

| Change | Result |
|---|---|
| PIP4: Gauss–Newton dynamics after the first model change (`--gn-after 1`) | 24/24 but 2.36 vs 2.09 s median: no gain, not adopted |
| LFDDP: 3-point step grid {1, 0.3, 0.1} instead of 5 | 24/24 but 3.5 vs 2.6 s median (more iterations): not adopted |
| (earlier, kept) LM step control, parallel line search on 5 CPU devices, CPU linearization for small problems, read-outs every 2nd step | see §13 |

### 14.4 Final comparison (two runs each; median seconds per seed)

| Task | PIP4F (PIP4 + widen + restart-on-exhaustion) | PLF (PIP→LFDDP + cycle; true-state hand-off on PushBox2d) | F5 (§10) |
|---|---|---|---|
| Fingers-hard (24) | 23, 23 · 2.07 s (seed 13: 0.010–0.011) | **24, 24** · 2.65–3.12 s | 23, 23 · 1.24 |
| Fingers (24) | 24, 24 · 0.67 | 24, 24 · 0.65 | 24, 24 · 0.57 |
| PushSphere2d (10) | 10, 10 · 0.47 | 10, 10 · 0.45 | 10, 10 · 0.77 |
| PushSphere2dHard (10) | 10, 10 · 0.40 | 10, 10 · 0.42 | 10, 10 · 0.48 |
| AllegroBallTableHard (10) | 10, 10 · 1.20 | 10, 10 · 1.13 | 10, 10 · 0.89 |
| PushMultiSphere2d (6) | 6, 6 · 0.39 | 6, 6 · 0.39 | 6, 6 · 1.0 |
| PushBox2d (6) | **6, 6** · 1.49 | **6, 6** · 1.10 | 6, 6 · 1.0 (TVLQR projection) |
| **Gate total (90)** | **89, 89** | **90, 90** | 89, 89 |
| Knob (20) | 18, 18 · 1.72 | **19, 19 · 1.05** | 18, 18 · 2.23 (KVf) |

- PLF is the first recipe at 90/90 in both runs, and the best knob result (19/20, smoothing ≤ 10, no task-specific projection). Its cost is fingers-hard time (2.7–3.1 s vs F5's 1.24 s).
- PIP4F matches F5's 89/90 with one solve and no bursts; faster than F5 on the pushing tasks, slower on fingers-hard and Allegro.
- Recommended: PLF where reliability matters most and on knob/pushing; F5 when fingers-type speed matters most.

### 14.5 Commands

```bash
# PLF (PIP→LFDDP), fingers-type / Allegro (mu0 1e-3) or pushers (mu0 1e-2, --lin-dev cpu)
python scripts/lfddp.py <Task> <a:b> <label> <out.jsonl> --mu0 1e-3 --warm pip --warm-ip 80 --lm 1 --mistrust 1 \
    --dwell 10 --par-ls 1 --ro-every 2 --cycle 2 --handoff-from incumbent
#   PushBox2d: --mu0 1e-2 --ip-mu 0.1 --ip-mumin 0.1 --handoff-from true --restart true --lin-dev cpu
#   knob:      --sig0 10 --mu0 1e-2 --ip-mu 0.1 --ip-mumin 0.1 --lin-dev cpu
# PIP4F
python scripts/pip.py <Task> <a:b> <label> <out.jsonl> --proj-acc 0 --mu 1e-3 --mu-min 1e-2 --fid-on stall \
    --mistrust 1 --widen 1 --restart-exh 3        # PushBox2d: + --readout lqr; knob: + --sig0 10 --mu 0.1 --mu-min 0.1 --readout lqr
```

## 15. Harder tasks: Allegro pen, Allegro jar, T-pushing (2026-11-22, eighth session)

Rows `results/hard/hard.jsonl`, plans `results/hard/plans/`; table `python scripts/eval_hard.py results/hard/hard.jsonl results/hard/plans` (re-simulates every returned plan under the true law; for clearance tasks it also reports the minimum link-object clearance along the **true** trajectory, "ok+clear" = goal < 0.01 and clearance ≥ −1 mm). One run each, settings of §14.5 (Allegro tasks as fingers/Allegro: μ₀ 1e-3; T-push as PushBox2d: F5 with μ₀ 0.1 + TVLQR projection, PIP4F with the TVLQR read-out, PLF with true-state hand-off).

New: `scripts/extra_tasks.py` registers **PushT2d** (sphere pusher, T-shaped block of bar + stem with x, y, yaw joints; seeded start pose with yaw ∈ ±1 rad; goal 5(x² + y²) + 0.5 yaw² < 0.01 ≈ 4.5 cm and 8°; N = 100) and **PushT2dHard** (yaw ∈ ±2.6 rad, N = 140). There was no T-push task in the repo. LFDDP gained the task's link clearance as a per-stage penalty (`--clear-w`, default the task's terminal clearance weight) with a back-off margin (`--clear-margin`).

| Task | F5 | PIP4F | PLF (PIP→LFDDP) |
|---|---|---|---|
| AllegroPen (1 instance, N 200) | 0/1 (0.597) · 186 s | 0/1 (0.597) · 153 s | 0/1 (0.597) · 212 s |
| AllegroJar (5) | 1/5 · 17.8 s | 0/5 · 15.7 s | **5/5 · 6.0 s** |
| AllegroJarC (5, link clearance) | 0/5 · 20.0 s | 2/5 · 16.8 s | 5/5 goal but 2/5 clear (−1…−4 mm) · 5.9 s; **with `--clear-margin 0.003`: 5/5 clear · 5.3 s** |
| PushT2d (6) | 3/6 · 2.4 s | **5/6** · 3.1 s | **5/6** · 2.6 s |
| PushT2dHard (6) | **3/6** · 1.8 s | 1/6 · 5.3 s | 2/6 · 5.2 s |

- **Jar:** PIP→LFDDP solves every seed with and without clearance, ~3× faster than the others' (failed) runs. Earlier one-shot results on AllegroJarC were 0/3 (R; 0.22–0.78); windows (WVCP) were needed. A stronger clearance weight alone did not remove the 1–4 mm violations (they come from the plan/true-law gap and from the feedback read-outs); the 3 mm back-off margin did.
- **Pen:** all three end at the same 0.597: they slide the pen across the palm to the goal's x, y (−0.025 → 0.008, y → −0.022 = goal) but never lift it (z stays 0.025 vs goal 0.10; the 7.4 cm height error alone is ~0.55 of the cost). Lifting needs a squeezing grasp against gravity, a different contact mode that none of the solvers discovers from the sliding basin. Earlier, only windows without lookahead solved this instance (0.0021).
- **T-push:** PushT2d is within reach (PIP4F and PLF 5/6); PushT2dHard (up to ±150° initial yaw) is not (best F5 3/6). The misses are far (0.3–2.9): the block must be pivoted around a long way, which needs many pusher repositionings. Long open-loop pushing is the task class where R needed the TVLQR projection and where windows did best.

What would plausibly help next:
- Pen: a lift-aware discovery (e.g. a few iterations at larger smoothing/barrier with the vertical goal weighted up, or an initial guess from a squeeze primitive), or windows; the shared basin suggests the planar goal terms dominate early.
- PushT2dHard: windowed planning (WVCP-style) or a subgoal on yaw; also two runs per arm, since these are single runs with 6 seeds.

## 16. Failure modes of T-pushing; what happened to AllegroPen (2026-11-22, ninth session)

### 16.1 T-push (from the saved plans, re-simulated under the true law; contact sequences along the true trajectory)

PushT2d per-seed outcome (final distance / yaw; start yaw in brackets):

| Seed (start yaw) | F5 | PIP4F | PLF |
|---|---|---|---|
| 0 (−53°) | miss: no motion | ok | miss: one 7-step push on the bar, T rotated −53° → −24°, barely translated (24.9 vs 25.1 cm) |
| 1 (−41°) | miss: no motion | ok | ok |
| 3 (+35°) | miss: no motion | miss: one 39-step push on the bar drives the T away (17.8 vs 15.6 cm) | ok: seven short pushes on the stem |
| 2, 4, 5 | ok | ok | ok |

- **Failure mode 1, too few strokes:** failing runs contain one push (or one long push); successes contain several strokes with pusher relocations in between (PIP4F seed 0: four bar strokes).
- **Failure mode 2, wrong face:** failing runs push the bar; successes on the same seeds push the stem or the inner corner of the T (F5's PushT2dHard seed-1 success ends with 33 steps touching bar and stem at once).
- Both are the pushing analogue of the fingers-hard regrasp: the solution needs a different discrete contact sequence than the basin the solver falls into. Relocating the frictionless point pusher means leaving contact and crossing free space, where the barrier attraction pulls back toward the nearest contact. Each failing run is self-consistent: restarts from its incumbent reproduce the same stroke pattern (PIP4F seed 3: three fresh restarts, 0.19–0.70).
- **F5's misses** are discovery failures (the T never moves).
- **Outcomes are path-sensitive:** PLF with the default IP barrier (μ 1e-3 → 1e-2) instead of 0.1 gets 2/6 with a different solved set; on PushT2d the union of PIP4F and PLF solves all 6 seeds.
- **PushT2dHard is not horizon-limited:** with 220 instead of 140 steps, F5 1/6, PIP4F 2/6, PLF 0/6 (vs 3, 1, 2 with 140). The misses there are large rotations left half done (start 90–140°, end 21–127°), i.e. the same stroke-count/face-selection problem over more strokes.

### 16.2 AllegroPen: what changed since the old repo

- `mujodico-main_fresh` (oldest copy): a different, easy pen task: timestep 0.05, horizon 15, goal = translate the pen by ±1 cm on the palm, no lift, no rotation, pen density 300.
- `mujodico-eval` (2026-09): the same model and start as today (dt 0.02, density 600), with `goal_option` 1 = today's goal (lift to z = 0.10 and turn upright). Its stored result for that goal (`allegro_pen.npz`, N = 200) has `goal_error` 0.017, which is the goal of the **stored plan's own final state** and already fails the 0.01 threshold.
- Its controls **do not lift the pen under the true law**: today's true-law rollout gives 0.815 (smoothed law 0.83). The stored plan is consistent to 0.3 mm per step except 12 steps with pen-position defects up to 1.5 cm, **all at steps 94–98, exactly where the pen leaves the palm** (z 0.036 → 0.051): the lift was produced by lifted (fictitious) contact force, then the plan continued consistently.
- So the solver did not regress: the old pipeline scored LMS plans on their own final state; today every method returns an exact true-law trajectory and is judged on it. Under that criterion no method (old or new) has lifted the pen; all three current methods find the planar slide (0.597).

## 17. Are the remaining failures B-stationary? (LPEC question; 2026-11-22, tenth session)

Context: `handoff_2026-11-14/HANDOFF.md` §1.2 showed that the no-contact start is B-stationary (no biactive index, the LPEC certifies it) and proposed an LPEC/branch step on biactive contacts as an outer loop; it was never implemented. Probe: `scripts/bstat_probe.py <Task> <plans...>` on returned plans (exact true-law trajectories). Per stage and contact: gap (MJX `efc_pos`) and true-law normal force; **biactive** = gap < 1 mm and force < 1e-6. **Multiplier sign test** at biactive indices: costate from a DDP backward pass of the task cost along the trajectory (planning law at smoothing 1e-3), reduced gradient of the cost-to-go w.r.t. the lifted force components g = f_cfᵀ λ_{k+1}; g clearly negative (< −1e-3 · max|∂J/∂u|) = pressing there lowers the cost to first order, i.e. a negative multiplier on λ ≥ 0 at a biactive index (not strongly stationary; under MPEC-LICQ not B-stationary): an LPEC would find a descent branch there.

| Case | Biactive (stage, contact) | With a descent branch | The contact the missing behavior needs |
|---|---|---|---|
| PushT2d misses (PIP4F s3, PLF s0) | 2, 1 | 2, 1, all on the face already being pushed, at stroke start/end | never touched; closest approach 33 mm, 62 mm |
| PushT2d successes (PIP4F s0, PLF s3) | 1, 8 | 1, 7 (same pattern) | – |
| F5 no-motion misses | 0 | 0 | B-stationary (as the 2026-11-14 no-contact case) |
| PushT2dHard s4 misses (F5, PIP4F, PLF) | 1, 1, 6 | 0, 1, 5 | unused face up to 93 mm away |
| AllegroPen slides (F5, PLF) | 10, 21 (fingertip–pen grazes, 2–3 contacts, steps ~36–103) | 10, 18, strongly negative | pressing at those grazes |
| Fingers-hard near misses (5 seeds) | 12–43 | 11–42 | – |
| Fingers-hard successes (3 seeds) | 16–34 | 12–22 | – |

Reading:
- **T-push: no.** The failing plans are nearly non-degenerate; the branch they need (a stroke on the other face, a second stroke after relocating) involves a contact 3–9 cm from touching, where no complementarity branch exists. The few biactive indices are stroke boundaries on the face already in use, and their descent branches (push a little longer/harder) appear in successes as well. An LPEC would refine the current stroke, not choose the missing one. F5's no-motion misses are B-stationary outright.
- **Pen: yes, plausibly.** The slide solutions have 10–21 fingertip–pen grazes (touching, zero force) where the first-order test says pressing lowers the cost, i.e. non-B-stationary points of the rigid problem. Pressing during those grazes is exactly the missing squeeze that lifts the pen. Why the smooth solvers miss it: at a graze the smoothed/true contact law has (near) zero slope in the penetration (force ∝ penetration^p at onset), so the gradient through the law vanishes; the rigid view, with force as a free branch variable, sees the descent. This is the lifted-force "division" argument of 2026-11-14 applied at the kink.
- **Fingers-hard: present but not discriminating.** Successes and near misses both have descent branches at grazes; the near misses were already fixed by the exploration cycle (§14).

Caveats: the sign test is the single-index version of the LPEC (each biactive index on its own; the real LPEC chooses a branch set jointly with the linearized dynamics and a trust region); MPEC-LICQ is not verified; the costate comes from the smoothed linearization; tolerances as stated. The decisive next check is a real LPEC at the pen solution: linearized dynamics about the true trajectory, branch variables on the biactive set (pen: 10–21 binaries, a small MIQP/MILP, or enumeration over the strongest few), trust region on δu; then re-solve (LFDDP) from the LPEC step and see whether the pen lifts.

## 18. Real LPEC at the pen solution; yaw-weight study on pushing (2026-11-22, eleventh session)

### 18.1 LPEC (scripts/lpec.py)

- **Model.** The problem is linearized about the true trajectory of the PLF slide plan (`results/hard/plans/PLF_AllegroPen_0.npz`, goal 0.597):
  - dynamics in (x, u, cf);
  - planning law at smoothing 1e-3, with a slack s ≥ 0 on the force rows of each biactive contact;
  - s ≤ M_F z and min(φ,0) ≤ φ + ∇φ·dx ≤ M_G(1−z), with z ∈ {0,1} per biactive (stage, contact), 21 of them here;
  - trust region |du| ≤ Δ, with dx bounded.
- **Solver and objective.** Gurobi 13 (gurobipy, in .venv).
  - Linear objective (`--quad 0`, classical LPEC): an MILP, optimal in 8–11 s.
  - Exact Gauss-Newton/PSD quadratic objective (`--quad 1`): Gurobi's MIQP root relaxation stalls in simplex, and barrier is not supported for an MIQP root.
  - So `--quad 1` = the MILP chooses the branch set, then a convex QP with z fixed (barrier) gives the step; `--nobranch 1` fixes z = 0 as an ablation.
- **Earlier failures, fixed.**
  - Round-2 LPECs were infeasible because of slightly penetrating grazes (gap < 0, one at stage 1). The gap constraint is now φ + ∇φ·dx ≥ min(φ, 0).
  - Tiny coefficients (< 1e-9) are dropped.

| LPEC step | Pressed | Linearized-plan goal | True goal of U*+du |
|---|---|---|---|
| MILP Δ 0.02–0.2 | 6–9 of 21 | lifts to z 0.11, then drops; artifact of the linear objective at the TR boundary | 0.63–0.84 |
| QP, branches from the MILP, Δ 0.05 / 0.2 | 5 / 10 of 21 | 0.599 / 0.603 | 0.877 / 0.872 |
| QP, no branches (z = 0), Δ 0.05 | 0 | 0.601 | 0.639 |

Re-solves from these steps, true-law goal (slide basin 0.597). "Lifted" = start from the LPEC's own (x, u, cf) plan. "Rolled" = start from U*+du with its true rollout (consistent). Seed 0, one run each.

| Start | LFDDP | PIP4F |
|---|---|---|
| Slide plan itself (control) | 0.597 | 0.597 |
| MILP Δ 0.05 / 0.2, lifted | 0.597 / 0.49–0.55 | 0.572 / 0.773 |
| **QP Δ 0.05 with branches, lifted / rolled** | 0.229 / **0.046** (pen to z 8.3 cm) | 0.176 / 0.565 |
| QP Δ 0.05, no branches, lifted / rolled | 0.509 / 0.597 | 0.605 / – |
| QP Δ 0.2 with branches, lifted | 0.419 | 0.652 |
| 8 random kicks of the same RMS (0.045), rolled | 0.113, 0.378, 0.345, 0.387, **0.002**, 0.268, 0.384, 0.234 | 0.599, 0.103 (kicks 0, 1) |
| Round 2: QP LPEC at the 0.046 solution (5 of 23 pressed), rolled / lifted | 0.597 / 0.224 | – |

Reading:
- **The slide is a fragile basin.**
  - The smooth local step (no branches) returns to it.
  - The branch step escapes it: at matched settings 0.046 vs 0.597, and 0.18–0.23 vs 0.51–0.61 lifted. Pressing at the grazes is what moves the solution.
  - Every random kick of the same size also escapes it. One kick + LFDDP **solves the pen under the true law (goal 0.0021, pen lifted to 9.9 cm, first lift-off at step 74)**: the first true-law pen solution in the project (`results/lpec/plans/LF_R4_AllegroPen_0.npz`).
- **The LPEC step is a good but not exceptional escape direction.**
  - 0.046 ranks 2nd among the 9 rolled LFDDP starts that escaped (the LPEC step and 8 kicks).
  - The LPEC's value is that it is deterministic and certifies non-B-stationarity; it does not pick the lifting branch better than chance.
  - Its own linearized prediction never contains the lift (the predicted decrease is in running costs). The lift appears only after the re-solve.
- **A second round does not help** (0.597 / 0.224 from 0.046). An outer LPEC loop would need monotone acceptance (keep the incumbent).
- **Outcomes depend strongly on the solver.** PIP4F from the start that gave LFDDP 0.046 gets 0.565, and the reverse holds for random kick 1.

### 18.2 Why PushT is harder than PushBox; yaw-weight study

Both tasks draw identical start poses per seed (same RNG call). `scripts/strokes.py` gives per-plan contact strokes, classifying the face by the contact normal in the object frame.
- PushBox solutions also use 3–8 strokes with face switches (+x ↔ +y around a convex corner). So stroke count alone does not explain the gap.
- The T's two misses are rotate-first strokes on the face nearest the pusher. Example: PIP4F seed 3 pushes the bar's underside. That lowers the T cost (0.30 → 0.19) through yaw while moving the T away, but would raise the cost under the box's yaw weight (0.158 → 0.164).

Yaw-weight variants (`extra_tasks.py`: planning Q[yaw] changed, success judged with the task's own metric_Q). Solved out of 6:

| Task | Planning yaw weight | PIP4F | PLF |
|---|---|---|---|
| PushT2d | 0.5 (task) / 0.2 / 0.1 | 5 / 3 / 2 | 5 / **6** / 4 |
| PushT2dHard | 0.5 (task) / 0.2 / 0.1 | 1 / 2 / 3 | 2 / 2 / 2 |
| PushBox2d | 0.1 (task) / 0.5 | 6 / **2** | 6 / **3** |

- **The yaw weight is a real factor.** Giving the box the T's weight breaks both solvers, including a T-style miss (PIP4F seed 4 pushes the near face for the whole horizon and drives the box away).
- **Lowering it on the T mostly reshuffles basins.** Per seed, PLF at 0.2 fixes seed 0, while PIP4F at 0.2 loses seeds 0 and 1. Low-weight misses are still wrong-face pushes (PIP4F 0.1, seed 2: bar underside for 54 steps).
- What remains is geometric:
  - The T's useful faces are narrow (6 cm bar ends) or in the concave pocket under the bar (stem sides).
  - Reaching them means leaving contact by several cm (§17: never-touched needed face, closest approach 33–62 mm). MJX produces one witness point per geom pair, so the far face of the bar is not represented at all while a nearer face of the same geom exists.

### 18.3 Prototype: planning-only per-face far-field contact candidates (negative)

- **Implementation.** `trajopt/_src/face_ff.py`, hooked into `lifted_shooting_transcription` via the module flag `transcriptions.FACE_FF` (default None = unchanged). Scripts: `--face-ff W` in `lfddp.py` and `pip.py`. The export-cache fingerprint includes FACE_FF.
  - For every (sphere, box) geom pair: one lifted normal force per side face (face fully covered by a same-body box dropped, e.g. the T stem's top), so PushBox has 1 + 4 forces and PushT 2 + 7.
  - Law: cf_f = W · (1 − exp(−(d_f − d_min)/1 cm)) · 2σ/(d_f + 5 mm). d_f is the around-the-box free-space distance from the sphere surface. The factor is 0 for the nearest face (MJX's own contact) and is switched off past 5 mm penetration.
  - Applied as a frictionless normal contact at the sphere's closest point on the face (qfrc = J_fᵀ cf_f).
  - true_step pads zeros, so truth is unchanged.
- **Unit checks.** The tail matches MJX's own far-field force at the same distance (2σ/d: 0.0042 vs 0.0044 at 9 cm). Push directions are correct. Law and Jacobians are finite, including in penetration.
- **Results (6 seeds; baselines §15/§18.2 without the candidates in parentheses):**

| Run | PushT2d PLF | PushT2d PIP4F | PushBox2d PLF | PushBox2d PIP4F |
|---|---|---|---|---|
| With IP barrier on the new forces (W = 1) | 0/6 (5) | – | – | – |
| Barrier-free new forces (W = 1) | 3/6 (5) | 2/6 (5) | 3/6 (6) | 3/6 (6) |

  The rest of the planned grid (W = 10, PushT2dHard) was stopped after these results.

- **With the barrier:** the IP barrier on the new forces rewards raising every face's tail at once, an amplified pull to the nearest contact. Every plan grabbed the faces nearest the pusher's start.
- **Without it, the cue is wrong, not missing.**
  - At the PushT seed-3 start, the costate's per-face values g_f = Σ_k f_cfᵀλ rank bar-underside (−325) and stem-bottom (−325) above stem +x (−163), the face a successful plan uses.
  - The first-order value of a face is dominated by the yaw it would produce. Rotation is cheap in these models (hinge damping 0.4 vs translational damping 20), so the cue prefers rotate-first pushes on the near faces: exactly the failing basin. The PushBox regressions are the same (seed 3: one short push on the near face).
- **Conclusion.** The T misses are not caused by the planner being unable to see the right face. Seen to first order, the right face looks worse than the wrong one. Choosing it needs lookahead over the stroke sequence (translate after rotating, relocate), which no first-order local cue supplies. The code stays in place, off by default.

### 18.4 LPEC-then-re-solve outer loop (scripts/lpec_loop.py)

- **Round, from the incumbent** (an exact true-law plan):
  1. LPEC (`lpec.py --quad 1`, trust radius Δ). No biactive index means B-stationary: stop.
  2. LFDDP re-solve from two starts: rolled (U*+du with its true rollout) and lifted (the LPEC's own x, u, cf plan).
  3. Accept the best re-solve only if it lowers the true goal.
- **Trust region:** on rejection (or no LPEC step), shrink Δ by 2.5 (0.05 → 0.02 → 0.008) and retry from the same incumbent, at most 2 times in a row. An acceptance resets the shrink count.
- **Fixes along the way:**
  - The fixed-branch QP falls back to NumericFocus 3 / homogeneous barrier, then to the MILP step, on Gurobi numerical failure.
  - The gap constraint is min(φ, 0) ≤ φ + ∇φ·dx.
- **Test set.** AllegroPen has no seed randomization: x0 and goal are identical across seeds. "Seeds" 0–4 are therefore 5 different PLF slide plans of the same task (controls differ by up to 0.9, all with goal 0.5972), i.e. repeated trials from different expansion points.

| Base plan | First version (no TR, stop at first rejection) | Trust-region loop, 6 rounds | Continued from the TR incumbent (up to 8 more rounds) |
|---|---|---|---|
| 0 | 0.2325 (419 s) | 0.1652, stalled (728 s) | – |
| 1 | 0.2025 (270 s) | 0.2267, round cap (805 s) | – |
| 2 | **0.0010 solved** (505 s, 3 rounds) | 0.1415, round cap (1143 s) | 0.0473, stopped by GPU OOM (1285 s) |
| 3 | 0.2217 (321 s) | 0.0925, round cap (1097 s) | **0.0068 solved** (1094 s) |
| 4 | 0.4758 (QP numeric failure) | **0.0027 solved** (859 s, 4 rounds) | – |

- **Every run escapes the slide.** Accepted rounds lower the goal monotonically, and the pen lifts to 5.4–9.8 cm.
- **Solves under the true law:** 3 of 10 runs (v1 base 2; TR base 4; TR + continuation base 3). Base 2's TR continuation was at 0.047 and still improving when it was cut off.
- **Two LFDDP re-solves of the same start differ a lot.** Base 2 was solved by v1 but reached only 0.14 in the first 6 TR rounds. Roll vs lifted wins about equally often, so both starts are worth running.
- **Small trust radii matter late.** Several accepted final steps came at Δ = 0.02 / 0.008, including base 3's solving step.
- **Cost:** 7–40 min wall per run. Each LPEC or re-solve is a fresh subprocess (JAX start-up + compile), and two chains shared the machine. A resident (in-process) version would cut most of that.
- **Caveat:** the GPU OOM that ended base 2's continuation came from other GPU jobs (`lfddp_v.py`), not started by this session.
