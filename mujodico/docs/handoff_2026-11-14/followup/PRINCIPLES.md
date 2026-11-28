# Reliable contact trajectory optimization with LMS + IP-PAS

Follow-up to `../HANDOFF.md`, maintained from 2026-11-14.

- **Code changes** are opt-in and uncommitted; the defaults reproduce the handoff baseline.
- **Harness:** `scripts/xp.py`, run as `scripts/lane.sh <out.jsonl> < results/<spec>.txt`, with `INIT=hold` for x0-held initial guesses.
- **Current planner:** `scripts/wvcp.py` (WVCP, §2); videos and diagnostic sheets via `scripts/viz.py`.
- **Raw rows:** `results/*.jsonl`.
- **Section order:** §1 principles, §2 the recipe, §3 current results, §4 open problems, §5 the dated log of everything tried. Sections 1–3 always describe the current state.

## 1. Principles

Six rules, each with the evidence that forced it (details in §5).

**P1. Relax only consistency; keep dynamics and force bounds hard.**
- Lifted multiple shooting (LMS) relaxes only γ = Φ_ε(x, u). Any term that lets Φ produce force where physics would not is a leak, and the solver will exploit it.
- Example: knob "ghosts", where the knob is rotated by velocity-amplified far-field force with the pusher more than 16 cm away (14/40 base seeds).
- Keep iterates where the time-stepping law is meaningful. A velocity bound is a cheap physical guard: invalid solutions had absurd speeds (10⁴ m/s, 14 rad/s).

**P2. Smoothing is one homotopy, and its endpoint is the true law.**
- Every smoothing-induced model change (the 1/φ tail, the lookahead τ, the far-field cap) is tied to the single parameter ε, so that ε → 0 recovers the unsmoothed law exactly (`match_lookahead`).
- At the planning ε the far field must depend on the gap only, not on velocity (`far_field_margin`): it is a continuation device, not physics.
- The plan is walked down in ε, and each step is accepted only if consistency holds.
- Without this, a "smoothed" plan is a plan for a different model. Any ε > 0 had silently switched the lookahead from δt to 2δt. Open-loop true-law success was 0/40 on knob and 9/20 on Allegro.

**P3. Never differentiate the contact solver twice: use dynamics-row curvature only.**
- Curvature of the consistency rows (∇²Φ through SAP) is the expensive, non-scaling part of the exact Hessian, and it hurts:
  - it blocks contact discovery (circle 0/5);
  - it pulls Allegro plans off consistency (2/5 vs 5/5);
  - knob does not need it once plans are executed with feedback.
- Dynamics-row curvature (∂(J(q)ᵀγ)/∂q) is cheap and sufficient.
- The consistency block is now skipped, not zero-weighted (7–15× faster on Allegro).

**P4. The barrier is a homotopy too; don't let it decide the contact mode.**
- The log barrier on lifted forces (thousands of γ ≥ 0) can outweigh the task cost early on. Its starting value picks the contact mode:
  - knob needs μ₀ = 0.1 to discover contact;
  - fingers needs μ₀ = 1e-3 to avoid a non-rotating clamp.
- No single value serves both, so discovery runs from a few starts and keeps the plan with the lower planning objective.
- Five starts, each serving a task that needs it:
  - μ₀ = 0.1 and μ₀ = 1e-3 (the two barrier ends);
  - μ₀ = 0.1 at 10× smoothing: a wider far-field basin for large-rotation knob goals from a held init (alone 37/40 knob plans, 2/24 fingers-hard);
  - μ₀ = 1e-3 with two seeded perturbations of the initial controls: on fingers-hard the regrasp sequence is chaotic in the iterate, so independent draws pay (alone, 1e-3 gives 12/24 and its perturbed copies 6/24 and 9/24; together 15/24).
- No start is good everywhere (for example μ₀ = 0.1 is 0/24 on fingers-hard; μ₀ = 1e-3 is 18/40 on knob), but the union is never worse than any subset (`results/hard_M5_selection.txt`).
- Select by the planning objective alone. Two alternatives were measured on the same per-start plans and lost on knob (35 → 27–29/40 with TVLQR) without gaining anywhere: consistent plans first, and the objective of the controls re-rolled under the smoothed law.
- Later phases restart the barrier low (1e-3, then 1e-4). Phases warm-start only the primal, so a restart at 0.1 undoes near-converged contact.

**P5. Return what was verified, not where the iteration stopped.**
- Within a phase, return the lowest-objective iterate whose consistency ≤ `best_tol`.
- Across smoothing phases, return the lowest-ε phase that achieved this; across starts, the lowest planning objective.
- Many runs end as `max_iter` or `restoration_failed` while holding valid solutions.

**P6. Judge under the true dynamics.**
- Success means reaching the goal (cost < 0.01) when the plan's controls are executed open-loop under the unsmoothed law from x0.
- The true law is the **full** constraint law: every force of the SAP solve is applied, joint limits included, as MuJoCo does (`rollout()` uses the transcription's `true_step`). Until 2026-11-16 the verification rollout applied only the contact forces, so joints could pass through their limits; see §5.
- Since 2026-11-17 deterministic XLA ops are off (1.8× faster on fingers), so identical runs differ (fingers-hard 18–21/24). Compare configurations as rates over at least two runs; set `XLA_FLAGS="--xla_gpu_deterministic_ops=true --xla_gpu_enable_triton_gemm=false"` (`DET=1` in `spd_run.sh`) to reproduce a run bit for bit.
- Earlier, knob needed TVLQR feedback because 400-step open-loop pushing amplifies 1e-3 force errors into radians. P7 removes that need.

**P7. Plan short, from the state the real system reaches, and look one window ahead.**
- Solve 1 s windows from the **true** state. Commit each window's controls by rolling them out under the unsmoothed law; the next window starts there.
  - The returned controls reproduce the returned trajectory exactly (stitch error 0.0 on every run).
  - Open-loop fragility disappears: knob goes from 7/40 to 40/40, with no feedback.
- Each window plans **two** windows ahead but commits one (overlap, as in Schwarz decomposition). This is needed when a maneuver is longer than a window:
  - the PushBox2d approach around the box: 0/6 → 5/6;
  - lag accumulating into the last fingers window: 12/24 → 19/24.
- Window targets are straight-line interpolations of the cost-weighted coordinates, with equal progress over the remaining windows. Intermediate windows carry a soft margin away from actuated joint limits.

**P8. Verify on the true law, and let the verification decide what to do next.**
- Every candidate is rolled out under the unsmoothed law and scored against its target. That one check replaces consistency as the acceptance test and decides:
  - whether to run the second discovery start (lazy starts);
  - when to stop the smoothing continuation (early exit);
  - whether to split a window in two;
  - whether to fall back from the lookahead plan to the plain one-window plan (only when that plan ends at less than half the cost);
  - never to commit a diverged (non-finite) rollout.
- Effects: knob 871 → 254 s and fingers 537 → 199 s per seed. FingerCircularKnob is solved, and AllegroPen improves from 0.2 to 0.019 (still a miss).

## 2. The recipe (WVCP-V3H + speed set S2: windows + lookahead + verification)

```bash
python scripts/wvcp.py <Task> <seeds> <label> <out.jsonl> --lazy --early --overlap 1 --ov-fallback \
    --commit-final --inner all --stop-tol 0.001 --warm \
    --inner-every 10 --iters-scale 0.5 --cap-escalate
```

**S2 (adopted 2026-11-17, §5):** no deterministic ops, true-law check every 10 iterations, halved phase caps, full caps for a window whose candidates all miss. Against S without deterministic ops: fingers-hard 23, 21 /24 in 832–857 s (S: 21, 18 in 1151–1282 s), knob 10/10 in 117 s (164 s), FCK 64–67 s (77 s); PushBox2d 5/6 in 205 s (6/6, 148 s): seed 0, which S passes at 0.0098, ends at 0.025. The paragraph below describes S.

**GPU kernels (code, 2026-11-17 night, §5):** Triton GEMM back on, except under deterministic ops; small-matrix Cholesky and products as fusible ops in the SAP solve and the implicit integrator (`mjx/_src/small_la.py`). Same S2 flags: knob 10/10 in 80 s, PushBox2d 5/6 in 197 s, fingers-hard 22, 22/24 in 651 s (warm caches), FCK ok in 79 s; −18% overall.

The speed set (2026-11-16 evening, §5) matches or beats R5 on success and final precision. Like for like (alone on the GPU), knob seed 1 goes from 110 s to 4 s (later seeds in a process; the first seed also pays ~10 s of cache loading); per-seed medians are 18 s knob, 28 s PushBox2d, 61 s fingers-hard, 64 s FingerCircularKnob (R5: 332 / 416 / 375 / 2321 s, but measured with 6 jobs sharing the GPU). Without the last line this is plain V3H.

**Inner solver** (each window): LMS + IP-PAS with the smoothing homotopy and principles P1–P5:
- `gauss_newton=False`, `far_field_margin=0.01`, `velocity_bound=5`, `match_lookahead=True`, `best_tol=0.01`;
- schedule D, P, Hk(0.1), Hk(0.01), Hk(0.001);
- two discovery starts, μ₀ = 0.1 and 1e-3, run lazily;
- x-held initial guess.

**Outer loop** (task-agnostic):
- **Windows and targets:** windows of Tw = 1 s. Each plans to the boundary two windows ahead (or the goal) and commits one window. The target moves the cost-weighted coordinates (slerp for quaternions) an equal share of the remaining way.
- **Margin:** intermediate targets add Σ((q−c)/h)^8 on limited actuated joints (weight 1).
- **Stitching:** every committed window is rolled out under the unsmoothed law.
- **Escalation** (all decided by true-law misses; window tolerance 0.01):
  - second start if the first misses;
  - homotopy stops at the first phase whose controls hit;
  - split into two halves if both starts miss;
  - one-window fallback if the lookahead misses and the one-window plan ends at less than half the cost;
  - a diverged rollout is never committed.

**Speed set S** (all measured alone on the GPU, §5):
- `--commit-final`: when the lookahead window already reaches the final goal under the true law, commit all of it (one solve fewer and no extra horizon length).
- `--inner all`: inside the solver loop, every 5 iterations, if the plan's own endpoint is within the stop tolerance, roll the controls out under the full true law; stop the phase when that passes too (`inner_verify`).
- `--stop-tol 0.001`: stop and commit at 0.001; success and escalation stay at 0.01. Stopping at 0.01 lands solutions just inside the threshold and cost seeds.
- `--warm`: start each window from the previous window's uncommitted lookahead, then the cold starts.
- Library side (no flag): no eager MJX in the solver constructor, and the traced solve is saved to disk (`~/.cache/mujodico_ippas/export`, keyed by a fingerprint of code, model and settings).

**Older speed option:** `--early-any --iters-scale 0.5` is about 1.8–2.4× faster on knob and fingers-randomized, but lost 1 of 6 fingers-hard seeds.

**Implementation:**
- Opt-ins in `ippas_lifted_multiple_shooting.py`:
  - `verify_fn` and `verify_any_phase` (early exit);
  - `batch_starts` (`vmap` over starts);
  - `u_rand` starts.
- The previous one-shot recipe (M5, 5 starts) is in §5 and remains the inner-solver reference.

## 3. Current results (true law, open-loop, x0-held init; single runs)

| Task | V3H | V3 | One-shot best | Median time (V3H) |
|---|---|---|---|---|
| PushSquareKnobTable | **10/10** (V3: 40/40) | 40/40 | 7/40 (TVLQR 35) | 235 s |
| FingersSphere2dRandomizedHardLong (±60–120°, 200 steps) | **18/24** | 19/24 | 15/24 (M5); 20/24 posture-reset strokes (task-specific) | 293 s |
| FingersSphere2dRandomized | 9/10 (miss 0.0101) | 9/10 (miss 0.0101) | 24/24 | 67 s |
| PushSphere2dHard | – | 10/10 | 20/20 | 55 s (V3) |
| AllegroBallTableHard | – | 10/10 | 20/20 | 63 s (V3) |
| **Held out** | | | | |
| PushBox2d | **5/6** | 5/6 | 1/6 (paper defaults 0/6 true law) | 315 s |
| PushCircularKnob | – | **6/6** | 0/6 | 471 s (V3) |
| PushMultiSphere2d | – | 6/6 | 6/6 | 21 s (V3) |
| AllegroCube (10 steps = one window) | – | 3/6 (V3G 4/6) | 1/6 | 167 s (V3) |
| FingerCircularKnob (1 instance) | **1/1** | 0/1 (diverged) | 0/1 | 902 s |
| AllegroPen (1 instance) | 0/1 (0.019) | 0/1 (0.22) | 0/1 (0.60) | 1814 s |

**Reading the table**
- **Run-to-run noise:** GPU nondeterminism flips about 20% of fingers-hard seeds between identical runs, so V3 vs V3H differences of 1–2 seeds are noise.
- **Timing:** times are with 5–7 jobs sharing one GPU.
- **Sources:** `results/V3.jsonl`, `results/V3H.jsonl`, `results/WV.jsonl`, `results/HO_H3.jsonl`.

## 4. Open problems

- **Fingers-hard**: V3H 18/24, 20/24 with one verified retry (reversed starts). The four remaining failures are the four largest goals (112–117°). At 250 steps, 3 of those 4 succeed, so this is mostly a time budget, not search.
- **Fingers-hard near-misses, earlier analysis** (6/24, final cost 0.013–0.029, 10–20° short of the goal).
  - Untried here: none of the variants below has been combined with more independent starts.
  - Tried without effect: warm starts, tighter window tolerance, joint-margin weight 3, backtracking, 10× terminal weight.
  - In the diagnostic sheets, actuated joints reach their limits in the last second: the windows use up the workspace before the final window. A progress-lead test (`--lead 0.25`: ask early windows for 25% more than the equal share) is in §5.
- **AllegroPen:** only windows without lookahead solved it (0.0021). With lookahead and fallback it reaches 0.019.
- **PushBox2d seed 4:** diagnosed (§5, R5): intermediate windows each miss their target slightly and the debt reaches the last window. Under deterministic ops and the full law it succeeds without backtracking (R5); the earlier failures were run-to-run variation.
- **Speed:** 2–30 min per seed under contention.
  - Phases nearly always hit their iteration caps.
  - Per-iteration cost hardly depends on horizon length: the associative scan already parallelizes in time.
  - The remaining parallel lever is batching:
    - starts (implemented; no gain on a saturated GPU);
    - windows, in a parareal-style predict-then-correct sweep (not built).
- ~~Divergent true-law rollouts~~ (FingerCircularKnob): **fixed**. The verification rollout dropped joint-limit forces; see §5, 2026-11-16 (R5).
- ~~GPU nondeterminism~~: **fixed** with deterministic XLA ops; see §5.
- **Parallel-in-time sweep:** built and correct, but no speedup on contact tasks; see §5.


## 5. Log (chronological)

### 2026-11-14 · Diagnosis and far field (handoff → 2P)

- **Base IP-PAS + LMS:** knob 30/40 on the planned goal, but only 8 physically valid. The rest are 14 ghosts (velocity-amplified far field) and tunneling.
  - Far-field margin (velocity terms faded for φ₀ > 1 cm): 0 ghosts.
  - Exact Hessian removes restoration failures but not ghosts.
- **Curvature ablation on circle (ok/valid):**
  - Gauss–Newton (GN) 5/5;
  - dynamics-row curvature plus GN on the rest 5/3;
  - consistency-only curvature 0/0;
  - full exact Hessian 1/1.
- **2P:** dynamics-only discovery, then a full-curvature polish with mu_min 1e-4.
  - Knob 38/36 (on goal/valid), circle 5/5, Allegro 4–6/20, fingers (single config) 0.
  - Rows: `results/{circle,knob,allegro,fingers}.jsonl`.

### 2026-11-15 · Allegro, Hessian split, warm barrier (2PD)

- **Existence test** (`results/allegro_rollout.jsonl`): rolling out the controls of inconsistent 2PV plans reached the goal on 5/6 seeds, with the same impulse. The squeeze is real physics.
  - Re-polish from the rollout: dynamics-only curvature 5/5, full curvature 2/5.
- **Hessian split.** `hess=[1,0,0]` previously still differentiated SAP twice. The consistency block now sits under `lax.cond`, giving 7–15× faster dynamics-only phases.
- **Warm-barrier polish** (mu_init 1e-3, 200 iterations): fixed knob seeds 26/34/35 (5 of 6 problem seeds valid vs 2 of 6), but 34/40 knob overall vs 36/40 (noise level). `results/knob_polish.jsonl`, `knob_2PW.jsonl`.
- **2PD** (dynamics-only in both phases, warm polish, `best_tol`):
  - Allegro 20/20 valid, verified by rollout (`allegro_2PD.jsonl`).
  - Knob 40/40 on goal but 14/40 consistent.
  - 3PD (adds a full-curvature close): knob 30/40, Allegro 20/20 (`all_2PD.jsonl`, `all_3PD.jsonl`).
- **`best_tol` lessons**
  - Use a separate dynamics-defect tolerance (1e-4): an interpolated init has small per-step defects.
  - Track only phases after discovery: static trajectories are exactly feasible.

### 2026-11-15 · True dynamics (H)

- **Replay of 3PD plans** under the true law (`replay_3PD.jsonl`): circle 4/5, Allegro 9/20, knob 0/40.
  - The ε≈0 model with the 2δt lookahead is worse than either the smoothed or the true law.
  - The per-step defects sit at 0–10 mm gaps: the plans push through a smoothing standoff.
- **`match_lookahead`** makes τ = δt·min(1, ε/ε_ref) and blends the far-field cap out by the same factor. It is bit-identical at ε_ref and exact at ε = 0.
- **Homotopy probe** (`homotopy_probe.jsonl`; ε×0.1, ×0.01, ×0.001):
  - dynamics-only closing: circle 5/5 and Allegro 10/10 exact under the true law;
  - full-curvature closing: Allegro 9/10;
  - knob: 2/10 open-loop.
- **TVLQR tracking** (`tvlqr.jsonl`): knob 3PD plans go from 0/40 open-loop to 36/40; 2PD plans reach 33/40. On Allegro the same design breaks 3PD plans (0/20).
- **Continuation acceptance:** stopping the homotopy at the first rejected step was too strict (circle seed 1 lost). The rule became: run every phase and return the lowest-ε consistent one, falling back to the polish.
- **Recipe H** (`all_H.jsonl`), true law: circle 5/5 and Allegro 20/20 open-loop; knob 40/40 planned, 33/40 with TVLQR; fingers (single config) 0.

### 2026-11-15 · Barrier start and two-start discovery (H2S → H2O)

- **Discovery mu_init sweep** (`all_H_muinit*.jsonl`):
  - 0.1: knob ✓, fingers ✗ (clamp);
  - 1e-3: fingers ✓, circle 3/5, knob 5/10;
  - 1e-2: knob 5/10, fingers ✓ on the plan but ✗ under the true law.
- **Two starts, consistency-first selection** (H2S): knob plans fell to 35/40, because a consistent but off-goal plan beat an on-goal one. Fingers randomized 22/24.
- **Two starts, objective selection** (H2O, current): knob 40/40 planned and 34/40 with TVLQR; fingers randomized 23/24 under the true law. Circle and Allegro pick the same start as H2S.
- **Harder tier with x0-held init** (`hard_HX.jsonl`): circle-hard 20/20, Allegro-hard 19/20, knob-hold 30 plans / 28 TVLQR, fingers-hard (100 steps) 4/24.

### 2026-11-15 · Third start and long horizon (E → H3)

- **E** (`E.jsonl`), the 10 failing knob-hold seeds with a third start {μ₀ 0.1, smoothing ×10}: 8/10 now plan to the goal, 6/10 with TVLQR. The extra smoothing is chosen on 27/40 knob seeds in H3.
- **E**, fingers-hard on 6 failing seeds at a 200-step horizon (H2O): seeds 4, 13 and 14 solved; 9 and 10 at about 0.03; seed 0 at 0.105. The solved plans regrasp.
- **H3** (`hard_H3.jsonl`), full harder tier with 3 starts, §3. The third start costs nothing on circle (20/20) or Allegro-hard (now 20/20), and fingers-randomized stays at 22/24 (seeds 5 and 14 near-miss at 0.02 and 0.05).
- **Run-to-run variance.** Fingers-hard seeds 13 and 14 solved in E but not in H3, with the same start-1 configuration (objective 27 vs 77). Determinism test (`runs D`, single start μ₀ 1e-3):
  - seed 13 alone, run twice: goal 0.297 and 0.029 (both `fallback1`);
  - seed 13 after seed 12: 0.0005 (`accepted4`, objective 26.9, matching E);
  - seed 12 itself: 0.26 here, 0.0002 in H3.
  - So the outcome is not order-dependent but chaotic in floating-point rounding: GPU reductions are nondeterministic, and on fingers-hard a last-bit difference decides between a regrasp that converges and one that stalls. Each solve is effectively a draw with success probability about 0.4.
- **I: more iterations** (`fhard_I_iters200.jsonl`). Discovery and polish at 200 iterations each, single start μ₀ 1e-3, on the 14 fingers-hard H3 failures: 2/14 solved (seeds 14, 22). That is no better than a fresh draw, so the near-misses are not under-iteration. Seed 6 became consistent at every ε while 0.069 off the goal: a genuine local minimum, not a stalled homotopy.
- **Deterministic GPU ops.** `--xla_gpu_deterministic_ops=true` fails to compile with XLA's Triton f64 GEMM; retried with `--xla_gpu_enable_triton_gemm=false`. With both flags, two runs of fingers-hard seed 13 are bit-identical (goal 0.03044, objective 41.3496), about 3× slower in wall time (225 s vs 79 s, including compilation, under shared load). Use `XLA_FLAGS="--xla_gpu_deterministic_ops=true --xla_gpu_enable_triton_gemm=false"` when comparing configurations seed by seed. Without them, report fingers-hard as a rate.
- **N: perturbed restarts** (`fhard_N_noise.jsonl`). On fingers-hard (200 steps), 3 starts at μ₀ 1e-3 that differ only in a seeded N(0, 0.05²) perturbation of the initial controls (new start key `u_noise: (scale, seed)`). Results:
  - true-law open-loop 17/24, TVLQR 18/24, plan 21/24 (H3: 8/9/10);
  - the winning start is spread 8/7/9, consistent with independent draws;
  - each start alone is consistent on about 1/3 of seeds.
- **Principle P4 extended:** when the mode choice is chaotic, sample it. A few cheap perturbations of the same start are worth as much as a different homotopy parameter.
- **Remaining failures are selection-limited.** On seeds 1, 2, 8 and 22 the chosen plan reaches the goal in the plan but was never consistent (`fallback1`), so it drifts under the true law. On seed 1 a consistent start (objective 24.9) lost to an inconsistent one (19.3).
- **M** (running): 5 starts on all tasks, with every start's plan scored (planned, open-loop true, TVLQR, and the smoothed-law replay objective), to choose the start subset and selection rule offline (`scripts/select_eval.py`).

### 2026-11-15 · Five starts, selection rule (M5)

- **M5** (`hard_M5.jsonl`): 5 starts on the whole harder tier, with every start's plan scored. `scripts/select_eval.py` compares start subsets and selection rules on the same draws (`hard_M5_selection.txt`).

  | Subset (selection by objective) | circle-hard | Allegro-hard | fingers-rand | fingers-hard (open-loop) | knob (TVLQR) |
  |---|---|---|---|---|---|
  | H2O {0.1, 1e-3} | 20 | 20 | 22 | 12 | 28 |
  | H3 {+10× smoothing} | 20 | 20 | 23 | 12 | 34 |
  | {0.1, 1e-3, 2 perturbed} | 20 | 20 | 24 | 15 | 30 |
  | all 5 | 20 | 20 | 24 | 15 | 35 |

- **Selection rules** on all 5 starts: objective 35/40 knob (TVLQR); consistent-first 27; replay objective 29. They tie elsewhere. The objective rule stays.
- **Oracle gap.** A perfect selector over the same 5 plans would reach knob open-loop 17/40, TVLQR 37/40, and fingers-hard 15/24. On fingers-hard, selection is already optimal and the remaining failures are failures of every start.
- **W: more and larger draws** (`fhard_W_noise02.jsonl`). On the 9 fingers-hard seeds that all five M5 starts failed, 4 extra starts at μ₀ 1e-3 with `u_noise` (0.2, seeds 3–6):
  - 3/9 rescued (seeds 0, 6, 23), each by exactly one of the four draws, so 18/24 overall with 9 starts;
  - on these hard seeds the per-draw success rate is about 1/12, versus about 1/2 on the solved ones;
  - the remaining 6 seeds (4, 5, 9, 10, 16, 17) look structurally hard rather than unlucky.
  - Further draws have diminishing returns. The next lever for fingers-hard should change the problem the draws sample (e.g. horizon or regrasp structure), not add draws.

### 2026-11-15 · Diagnosis: model or planner? (report: https://claude.ai/artifact/6eQJ1b2UjhvAfaaK1akFwW)

- **Consistent ⇔ executes correctly.** On H3, every consistent plan succeeds open-loop under the true law on circle, Allegro and fingers (all 70), and no unverified fingers plan does (0/18). Knob is the exception: 2/6 consistent and 4/34 unverified succeed.
- **Error decomposition** (`decompose.py`, `dec_*.jsonl`). Final object-angle error split into planning (plan vs replay under its own smoothed law) and modeling (smoothed vs true law), medians in rad:
  - fingers-hard consistent: 0.0004 / 0.003;
  - fingers-hard unverified: 0.42 / 0.32 (residual ≈ 5);
  - knob consistent: 0.10 / 0.24 (residual 0.007);
  - knob unverified: 0.68 / 0.62.
- **Sensitivity** (`sens.py`, `sens_*.json`), |dθ_N/dω_t| under the true law along consistent plans:
  - knob 20–40 s in the first second, 0.1–1 s while in sustained contact (free coasting I/b = 0.22 s);
  - fingers 0.003–0.1 s throughout.
- **Fingers-hard difficulty vs goal angle:** per-start success 0.80 (20–60°), 0.50 (60–80°), 0.23 (80–100°), 0.10 (100–120°). Successful plans rub one fingertip at the friction limit (μ = 0.2) while the other holds, with short releases to reposition; failures stall at 45–70° with a joint at its limit and forces across a gap.
- **Q experiments** (`results/Q.jsonl` when copied):
  - re-seed from rollout: fingers-hard 12/24, every goal-reaching plan transfers; knob 6/36 open-loop;
  - 10× tighter tolerance: knob 3/40 open-loop (TVLQR 34).
- **Conclusion.** Neither task is limited by the contact model.
  - Fingers-hard is a search problem: a longer rub-and-reposition sequence that the solver rarely finds.
  - Knob is a robustness problem: the cost admits flick-and-coast plans with 100× amplification.
  - Running: sub-goal decomposition (fingers-hard, `subgoal.py`); knob velocity penalty (`PushSquareKnobTableQS`).
- **Visualization:** `scripts/viz.py` renders plan vs true replay (EGL, MP4/GIF), writes a diagnostic sheet and a viser `.pkl`; outputs are in `media/`.

### 2026-11-15 · Sub-goals: the regrasp is the hard part (SG → SGR)

- **QS** (`QS.jsonl`, knob with knob-velocity stage weight 0.1): 7/40 open-loop, TVLQR 31. Consistent plans now work open-loop 4/5 (H3: 2/6), but only 5/40 are consistent.
- **QSR** (`QSR.jsonl`, QS plus rollout re-seed): 8/40 open-loop. All are consistent by construction, but only 23/40 reach the goal.
- **SG** (`SG.jsonl`, fingers-hard split into 2 equal rotation sub-goals over 2×100 steps, one deterministic start μ₀ 1e-3, then polish): 9/24.
  - Sub-goal 1 is always solved cleanly.
  - Sub-goal 2 stalls about 35° short, because stroke 1 ends with the fingers wound up near their joint limits.
- **SGR** (`SGR.jsonl`, as SG, but sub-goal 1 also returns the actuated joints to their x0 posture, weight 1, ×100 terminal): **20/24 open-loop under the true law, with one deterministic start per sub-problem and no restarts.** The best restart recipe (N, M5) had 17/15.
  - Stroke 1 rotates 40–49° and ends with the fingers exactly at (30, −60, −30, 60).
  - Stroke 2 completes the rotation from a fresh grasp.
  - The concatenation is the returned plan. Polishing it on the full horizon breaks consistency (unverified 19/24) and is dropped.
  - Failures are the four largest goals (106–112°).
- **New principle (P7, candidate): decompose long contact sequences into strokes that end in a reusable posture.**
  - The combinatorial part of dexterous planning is the sequence of make/break events.
  - A sub-goal that returns the actuators to their start posture turns a long sequence into repeated short ones, each in the regime the solver handles reliably.
- **Running:** fingers-hard with 3 strokes; knob with 4 quarter-turn sub-goals.
- **SG3** (`SG3.jsonl`, 3 strokes with posture resets): 18/24.
  - Every goal up to 101° succeeds (16/16); large-angle runs sometimes stall in stroke 2.
  - It fails on different seeds from SGR, so "2 strokes, verify by true-law replay, else 3" gives 22/24; seeds 5 and 13 fail both.
- **KSG** (`KSG.jsonl`, knob in 4 quarter-turn sub-goals of 100 steps): **14/40 open-loop**; every earlier knob variant was 6–8.
  - All sub-problems are consistent on 19/40 seeds (H3: 5/40), and 12 of those work open-loop.
  - Failures: sub-problems turning more than about 60° in 100 steps go unverified, plus residual fragility.
  - Running: 8 sub-goals, with and without the velocity penalty (KSG8).
- **KSG8** (`KSG8.jsonl`, knob in 8 sub-goals of 50 steps; sub-plans stitched at the *plan* end state). Open-loop success, scored with the original metric:
  - plain task: 15/40 (20 seeds with all sub-plans consistent, 14 of them OK);
  - velocity-penalty task (QS): 18/40 (23 consistent, all 18 successes among them).
  - More sub-goals add little over 4 (14/40), so stitching at the plan end state is the limit.
- **Why knob never needed a regrasp** (contact counts on H3 plans):
  - knob plans stay in contact 96% of the time after first touch, with 0.4 releases per plan; the free pusher orbits the knob, so rotation is a closed loop in actuator space;
  - fingers plans release one finger 4.2 times per plan; rubbing sweeps bounded joints, so rotation accumulates in actuator space and forces make/break cycles.
  - General statement: difficulty scales with how much object motion must be produced per unit of actuator workspace, i.e. the number of forced mode cycles, not with object motion itself.
  - Prediction: FingerCircularKnob (jointed finger, ±90°) will behave like fingers-hard, not like the pushed knob.

### 2026-11-16 · A general planner: windowed, verified contact planning (WVCP)

**Why.** Posture-reset strokes (SGR) are task-specific. WVCP keeps the useful part, which is short sub-problems, and makes it task-agnostic.

**Algorithm** (`scripts/wvcp.py`):
1. Split the horizon into windows of Tw = 1 s.
2. Window targets: interpolate the cost-weighted coordinates from the current true state toward the goal, with equal progress per remaining window (slerp for quaternions).
3. Intermediate windows add a soft margin Σ((q−c)/h)^8 on limited actuated joints (capability preservation).
4. Each window is solved from the **true** state reached so far.
5. Each window's controls are rolled out under the unsmoothed law, and the next window starts there. The output controls reproduce the output trajectory exactly under the true law (stitch error 0.0 on every run).
6. Escalation if a window misses its target.

**WV results** (Tw = 1, 2 starts, split escalation; true law, open-loop):

| Task | WV | One-shot H3 | Note |
|---|---|---|---|
| PushSquareKnobTable (40) | **40/40** | 7/40 (TVLQR 18) | open-loop fragility removed by true-state re-solving |
| FingersSphere2dRandomizedHardLong (24) | 12/24 | M5 15, SGR 20 | every miss is near (0.011–0.028): lag accumulates into the last window |
| PushCircularKnob (6, held out) | **6/6** | 0/6 | |
| FingerCircularKnob (1 instance; the task ignores the seed) | **1/1** | 0/1 (no contact found) | prediction "behaves like fingers-hard" not testable on one instance |
| PushMultiSphere2d (6, held out) | 6/6 | 6/6 | |
| AllegroCube (6, held out) | 3/6 (others 0.047–0.14) | 1/6 | |
| AllegroPen (1 instance; ignores the seed) | **1/1** (0.0021) | 0/1 (0.598, never moves) | |
| PushBox2d (6, held out) | 0/6 | 1/6 | see below |

**PushBox2d diagnosis.**
- The paper defaults reach the *planned* goal on 6/6 (0.001), but true law 0/6. The plans are inconsistent (residual 0.1–1.8) and push with the velocity-amplified far field: a model exploit, not a solution.
- With the honest model, the box must travel toward the pusher's side, so the pusher has to circle the box (about 0.6 m at ≤0.5 m/s, ≈1.2 s) before any useful contact. No local contact gradient points that way.
- One-shot H3 plans do find the maneuver in the model but never pass the consistency test (all `fallback1`). Without the far-field margin it is the same: 0/6, 0.015–0.49.
- Eight piecewise-constant random-control starts did not help (seed 0: best 0.098).
- WV fails differently: the approach takes longer than one window, so no window can make progress, and every window converges to "do nothing" (box never moves).

**Last-window fixes tried for fingers-hard**:
- **Scaling the window terminal weight**: worse (seed 0: ×1 0.011, ×10 0.019, ×100 0.017).
- **Backtracking**: on a final miss, re-solve from an earlier true-law boundary over the longer remaining horizon. It fixed 2 of 8 failures; the longer re-solves mostly end unverified, and the cost is up to 3 extra solves. Dropped.
- **Overlap (receding horizon)**: each window plans k = 1 window further ahead (toward the further target) but commits only its own steps. This is the practical lesson from overlapping Schwarz decomposition (Na, Shin, Anitescu, Zavala 2020): truncation error decays with overlap.
  - First results: fingers-hard seed 0, which failed every WV variant, succeeds at 0.0012.
  - PushBox2d seeds 0 and 1 succeed (0.005, 0.006; WV 0.40 and 0.54, H3 0.33 and 0.39). The lookahead lets a window spend its committed second on an approach that only pays off in the next one.

**Speed.**
- Per IP-PAS iteration, a 50-step window costs 0.19 s and a 400-step horizon 0.29 s: the parallel associative scan already makes the solve nearly length-independent. K sequential windows therefore cost about K/1.5 one-shot solves.
- **Lazy starts**: the second start runs only if the first misses its target under the true law. **Verified early exit**: stop the smoothing continuation once the accepted iterate's true-law rollout hits the target (`verify_fn` hook in `_solve_one`). Together: knob seed 0 871 → 254 s, fingers seed 12 537 → 199 s, both still successful.
- **Batched starts** (`batch_starts=True`, `_solve_batch`): IP-PAS vmapped over starts, unbatching parameter leaves that agree so their `cond`s stay branches. Results match the sequential path, but no gain on a saturated GPU (74 vs 71 s for 3 starts). A synthetic B = 4 batch gave 2–3× throughput. To re-measure on an idle GPU.
- Phases nearly always run to their iteration caps (101/101/51/51/51): the solver rarely meets its tolerance. Iteration count, not problem size, sets the cost.

**Candidate principle (P8): verify-and-escalate on the true law.** Every decision in WVCP is checked by rolling out under the unsmoothed law, and that check also decides when to stop:
- skip the second start;
- stop the homotopy;
- split, or look further ahead.

This replaces consistency as the acceptance test (consistency was a proxy for it, P6), and it makes the returned controls valid by construction.

### 2026-11-16 · WVCP with lookahead (V3), and what else was tried

**V3 = WVCP + lazy starts + verified early exit + overlap 1** (`wvcp.py --lazy --early --overlap 1`; results in `results/V3.jsonl`). True law, open-loop, x0-held init:

| Task | V3 | Median time | Earlier best |
|---|---|---|---|
| PushSquareKnobTable (40) | **40/40** | 195 s | WV 40/40 (422 s); one-shot 7/40, TVLQR 35 |
| FingersSphere2dRandomizedHardLong (24) | **19/24** (misses 0.010–0.036) | 262 s | SGR 20/24 (task-specific), M5 15/24, WV 12/24 |
| PushSphere2dHard (10) | 10/10 | 55 s | 20/20 |
| AllegroBallTableHard (10) | 10/10 | 63 s | 20/20 |
| FingersSphere2dRandomized (10) | 9/10 (miss 0.0101) | 170 s | 24/24 |
| PushBox2d (6, held out) | **5/6** | 297 s | WV 0/6, one-shot 1/6, paper defaults 0/6 true law |
| PushCircularKnob (6, held out) | **6/6** | 471 s | WV 6/6, one-shot 0/6 |
| PushMultiSphere2d (6, held out) | 6/6 | 21 s | 6/6 |
| AllegroCube (6, held out; 10 steps = one window) | 3/6 | 167 s | WV 3/6, one-shot 1/6; run-to-run noise dominates |
| AllegroPen (1 instance) | 0/1 (0.22) | 1773 s | WV **1/1** |
| FingerCircularKnob (1 instance) | 0/1 (diverged rollout, NaN) | 291 s | WV **1/1** |

**Findings**
- **Lookahead is a trade-off.** It is needed when a maneuver is longer than a window (PushBox2d's approach: 0/6 → 5/6; fingers last-window lag: 12 → 19/24). It hurts when per-window progress is the bottleneck: each lookahead solve must reach a target twice as far away. On AllegroPen it misses that target by 0.14–0.55 every window (three runs: 0.22, 0.21, 0.18), where 1-window solves succeed.
- **Fix in test (V3G, `--ov-fallback`):** if the lookahead solve misses its far target, also solve the plain one-window problem. Commit the one-window plan if it hits, or if it ends at less than half the lookahead plan's committed-state cost (both measured against the one-window target). This is verify-and-escalate again.
  - It fires where expected: PushBox2d 2/4 seeds once each; AllegroPen in 2 windows (0.22 → 0.022, still a miss); never on single-window tasks.
- **Divergence guard.** On FingerCircularKnob one lookahead plan's true-law rollout diverged (plan miss 7e-6, true rollout NaN from step 153). The NaN was committed and propagated.
  - Now a non-finite rollout counts as an infinite miss.
  - A non-finite committed window is replaced by the one-window solve, or by zero controls.
  - The underlying simulator blow-up (finite controls ≤ 2, unsmoothed SAP law) is not yet diagnosed.
- **Did not help on the fingers-hard near-misses** (same seeds, true law):
  - warm-start each window from the previous plan's uncommitted tail (13 fixed, 14 and 4 worse);
  - tighter intermediate tolerance, tol-mid 0.003 (seed 13: 0.0103 → 0.011, 2× slower);
  - joint-limit margin weight 3 (13: 0.0175, 14: 0.0148);
  - backtracking (2/8, see above).
  - All misses end 10–20° short of the goal. In the diagnostic sheet of seed 0, right_joint2 reaches its +100° limit in the last second, so the remaining limit is workspace.
- **Speed variants** (`--early-any`: early exit may also stop after the discovery phase; `--iters-scale 0.5`: halve every phase's iteration cap):
  - `early-any` alone (V4A) loses seeds: fingers-hard 1/3 where V3 had 3/3. Discovery-phase plans pass the window check but leave lag.
  - `early-any` + half caps (V4B) on the same seeds: knob 6/6 in 866 vs 1588 s; fingers-rand 3/4 in 300 vs 729 s; fingers-hard 5/6 vs 6/6 at similar time. It is a speed option, not the default.
- **Window length vs lookahead** (PushBox2d, Tw = 2 s without overlap): seed 0 0.228 (V3 0.005), seed 1 0.006. Lookahead, not window length, solves the approach.

### 2026-11-16 · Lookahead fallback (V3G → V3H), progress lead, start-order retry

- **First fallback rule (V3G)** also committed the one-window plan whenever it merely hit its target. On fingers-hard that fired in the third window even when the lookahead plan was as good (0.0070 vs 0.0072), discarding the lookahead: 4/7 on the first seeds.
- **V3H** commits the one-window plan only if it ends at less than half the lookahead plan's cost. Full results are in §3 (`results/V3H.jsonl`):
  - fingers-hard 18/24 (V3 19/24);
  - knob 10/10;
  - fingers-rand 9/10;
  - PushBox2d 5/6;
  - FingerCircularKnob 1/1;
  - AllegroPen 0.019.
- **Progress lead** (`--lead 0.25`: early windows target 25% more than the equal share of the remaining progress), all 24 fingers-hard seeds: 17/24 vs V3H 18/24 (`results/V3HL_lead.jsonl`).
  - Five seeds flip in both directions: fixed 1 and 6; lost 8, 14 and 17.
  - Seeds 4, 9, 10 and 13 fail under every WVCP variant: V3, V3G, V3H and lead. They are exactly the four largest goals (|Δθ| = 111.9°, 112.2°, 116.6°, 117.4°). Every goal up to 110.7° has been solved by at least one variant. This looks like a capability limit of 200 steps at ±1 rad/s actuators with these joint ranges, not noise or a search failure; it is not verified (e.g. by a 250-step horizon).
- **Pooled across reruns:** the variants V3, V3H and V3HL together solve 20/24 fingers-hard seeds. Because success is verifiable by rollout, "re-plan on a verified failure with a different deterministic variation" is a legitimate last escalation. Tested with the discovery starts in reversed order (`--rev-starts`) on the six V3H failures (`results/V3H_retry_and_250.jsonl`): it fixes seeds 1 and 6 (0.0006, 0.0053) and misses all four largest goals (0.021–0.024). **V3H + one verified retry = 20/24.** It does not fix PushBox2d seed 4 (0.498).
- **Capability test**: the same four largest-goal seeds with a 250-step horizon instead of 200 (`--horizon 250`, 5 windows): **3/4 succeed** (seeds 4, 9, 10: 0.0012, 0.0095, 0.0091; seed 13: 0.0275).
  - The residual fingers-hard failures are mainly a time budget for ≥112° at these actuator limits, not a planner failure.
  - With rollout verification the planner can tell the two apart: a retry that does not help, and more time that does.

### 2026-11-16 · Correct true law, determinism, PushBox2d seed 4, parallel-in-time sweep (R5)

**GPU nondeterminism (fixed).** The same window solved three times in one process (fingers-hard seed 5, 100 steps) gave controls differing by up to 1.94. With `XLA_FLAGS=--xla_gpu_deterministic_ops=true` the three repeats are bitwise identical; solve time is unchanged (28 s), compile goes from 50 s to 131 s. A full planner run (knob seed 0, sweep) reproduced bit-for-bit in a separate process. All R5 runs use the flag.

**FingerCircularKnob NaN (root cause, fixed).** Five dumped divergent rollouts (`DUMP_NAN` hook in `wvcp.py`) all show the same pattern: finger_joint2 drifts past its ±π/2 limit with no limit force, then the finger–knob contact force grows ~10³× per step until NaN.
- Cause: in `lifted_shooting_transcription`, `step1` solves SAP with **all** constraint rows (contacts, joint limits) but keeps only the contact rows; `step2` integrates with contact forces only. The joint-limit force is dropped, so at a limit the contact force (computed against a limit that pushes back) is unbalanced and feeds back.
- Plans never see this (the optimizer keeps joints inside `x_bounds`); the open-loop verification rollout did.
- Fix: `dynamics.true_step` applies every SAP constraint force (MuJoCo's semantics); `IppasLiftedMultipleShooting.rollout()` uses it (`full_law_rollout = True`, default). Planning dynamics are unchanged.
- Check (`scratchpad lawcheck.py`, `results/R5_lawcheck_*.jsonl`): all 5 blow-ups become finite (limit penetration ≤ 0.023 rad, soft-constraint compliance). Where no limit is touched the two laws are **bit-identical** (max difference 0 on every saved run).
- Consequence for earlier results: some fingers-hard "successes" passed through a joint limit (V3: 10/19 by > 0.02 rad, up to 0.21; V3H: 4/18, up to 0.51). Re-rolled under the full law, **one** success is lost (V3 fingers-hard seed 18 → 0.365); all V3H successes and every other task stand.

**PushBox2d seed 4 (diagnosed).** Window logs: each intermediate window misses its interpolated target slightly (true miss 0.04–0.12), the debt accumulates, and the last 1 s window cannot close a 0.5 residual. Re-solving from boundary 1 straight to the goal over the remaining 3 s reaches 0.0006 (earlier `--backtrack 4` run). This is P8's verify-and-escalate applied to the whole remaining horizon, and it runs only on a verified final miss, so it can only help: recipe **V3HB = V3H + `--backtrack 3`**.

**Parallel-in-time sweep (`scripts/pwvcp.py`, built; negative result on speed).**
- Batched multi-window solve: `IppasLiftedMultipleShooting.solve_many(items, pad_to, verify)` vmaps the jitted IP-PAS solve over problems with different x0/goal/margin/start (one compile per horizon and batch size), with per-item verified early exit.
- First measurement (knob, 100-step windows): batch of 1 = 13.1 s vs 5.9 s for the plain solve, batch of 8 = 43 s: **no throughput gain**. Cause: the solver is a state machine in one `while_loop`; under `vmap` every `lax.cond`/`lax.switch` with a per-problem predicate becomes "run all branches and select", so linearization, both KKT factorization paths and line-search evaluation ran on every loop step.
- Fix in `ippas.py`: `VMAP_AXIS` + `_bcond`/`_bswitch`. When a batch is traced with a named axis, a branch whose predicate agrees across the batch (collective `pmax == pmin`) is taken for real; only disagreement falls back to select. Result: batch 1 = 6.3 s, 4 = 14.6 s (1.6× throughput), 8 = 24.0 s (**1.9×**). Compile is 3–10 min per batch size.
- Sweep: predict every window's start (sweep 0: straight-line object coordinates, robot held; later: true-law rollout of the previous window's current plan), solve all uncommitted windows at once, then walk forward through the true law, committing the exact first window and every later window whose controls still hit its target from the actual state. At least one window per sweep; output is one true-law rollout (stitch error 0).
- Outcome: knob seed 0 needs 8 sweeps for 8 windows (7 with warm-started re-solves); every speculative window is rejected (e.g. planned miss 0.0001 → 0.089 from the actual start, up to 1.5). Solve time ≈ 220 s vs 149 s sequential. On fingers seed 0, sweep 2 committed three windows only because the first acceptance rule (actual ≤ 1.1 × planned) let poor plans through; it now requires a hit (≤ 0.01) from the actual state.
- Why: the exact window is re-solved every sweep and lands on a slightly different plan; the next window's open-loop controls, planned from the old predicted state, do not survive the difference. That is the missing exponential decay of sensitivity again, plus a solution map that is not continuous in the start state (multimodal local solves). Parareal needs both.
- What is kept: `solve_many` with uniform branches (1.9× throughput) is the right tool for parallel work *within* a window: batched starts, candidates or retries.

**R5 evaluation (V3H + `--backtrack 3`, full constraint law, deterministic ops; `results/R5_V3HB.jsonl`).**
- Knob 10/10 · fingers-hard 19/24 (fails: seeds 1, 4, 9, 10, 14; seed 14 at 0.0100) · PushBox2d **6/6** · FingerCircularKnob 1/1 · AllegroPen 0/1 (0.224; V3H earlier 0.019).
- PushBox2d seed 4 succeeded **without** backtracking (466 s; and 0.0034 in 158 s in a solo rerun). Its earlier failures were run-to-run variation, not a structural limit. Backtracking fired on the fingers-hard failures and fixed none of them, while doubling or tripling their time (e.g. seed 9: 575 → 1594 s). **Verdict: drop backtracking from the default recipe**; keep it as an opt-in.

**Why runs got slower (controlled A/B, `results/R5_timing_ab.jsonl`).** Knob seed 1 alone on the GPU, same 1,616 iterations in every configuration, cache-warm repeat:
- deterministic ops off/on × full law off/on: 99 / 103 / 107 / 106 s total; solve 66 / 68 / 74 / 74 s.
- Deterministic ops cost ≈ 10%, the full law ≈ 3%.
- The same seed took 164 s in the 6-lane R5 evaluation (0.096 s/it vs 0.041 solo) and 133 s in the earlier 5–7-job run: **GPU contention is the main factor**, worsened by the batched sweep lane. Benchmark timings should be taken one job at a time.

### 2026-11-16 (evening) · Where the time goes, and the speed set S

**Profile** (knob seed 1, alone on the GPU, warm persistent compile cache, 110 s; `scripts/prof.py`, `prof2.py`): real work was only about 30 s (1,616 iterations at ~8 ms, plus rollouts).
- ~35 s: the `IpPasSolver` constructor ran the stage equality (a full MJX forward) eagerly for a shape probe and the identity-block Jacobian check: 1,787 tiny XLA compiles, each below the persistent cache's 1 s threshold, so paid in every process.
- ~40 s: per horizon length, tracing `_solve_impl` (12 s), lowering (1.5 s) and loading the compiled program from cache (6.5 s); knob uses 2 lengths, split/backtracked fingers up to 4.
- Earlier "0.041 s/iteration" was total time over iterations; the true per-iteration cost is ~8 ms.

**Fixes, in order** (knob seed 1: 110 s → 26 s; results bit-identical for the first two):
1. `jax.eval_shape` for shape probes, `jax.jit` around the Jacobian check: −35 s per process.
2. Traced solve exported with `jax.export` and pickled to disk (jax's own serializer needs the optional `flatbuffers` package, not installed); reused only when the fingerprint of package sources, model bytes, task-structure arrays and constructor settings matches; any failure falls back to tracing. 110 → 46 s. The first run after any code change compiles cold (85–160 s).
3. `--commit-final` (above): 46 → 32 s.
4. In-loop verified stop (`inner_verify`, `ippas.py` `stop_fn`, status `user_stop`): phases stop after 5–15 iterations instead of 101.

**Solo evaluations** (knob 0–9, PushBox2d 0–5, fingers-hard 0–23, FingerCircularKnob; `results/SPD_*.jsonl`). Success / median final cost on successes / total time:

| Variant | Knob | PushBox2d | Fingers-hard | FCK |
|---|---|---|---|---|
| R5 (6 jobs sharing GPU) | 10/10 · 0.0002 · – | 6/6 · 0.0027 | 19/24 · 0.0055 | 1/1 · 2321 s |
| inner stop, accept phases, stop tol 0.01 | 10/10 · 0.0022 · 183 s | 5/6 · 0.0023 · 351 s | 17/24 · 0.0091 · 1645 s | 1/1 · 220 s |
| inner stop, all phases, stop tol 0.01 | 10/10 · 0.0018 · 95 s | 5/6 · 0.0055 · 213 s | 18/24 · 0.0095 · 1363 s | 1/1 · 129 s |
| + stop tol 0.001 | 10/10 · 0.0001 · 279 s | 6/6 · 0.0003 · 365 s | 20/24 · 0.0037 · 2191 s | 1/1 · 259 s |
| **+ warm start (S)** | **10/10 · 0.0002 · 186 s** | **6/6 · 0.0004 · 196 s** | **21/24 · 0.0021 · 1732 s** | **1/1 · 64 s** |

- Stopping at the success tolerance itself lands every window just inside it; the worse start states cost seeds downstream. A 10× tighter stop tolerance restores precision and success.
- S fingers-hard failures: seeds 4, 9, 10 (all failed in R5 too).

**Tried and dropped:**
- Abandoning a start early (per-phase true-law probe, `--probe`, `--abandon`): failing starts end only just above 0.01 (0.0107–0.07) and look like succeeding ones early on (succeeding starts reach 0.22 after phase 0 and 0.026 after phase 2). The only rule that cuts no eventual success (phase 2 > 0.03) saves 5% of iterations with a thin margin. Not adopted.
- Batched starts on a miss: under S most fingers windows that reach a second cold start are the 11 three-candidate windows (~410 s); batching cold A and B would save roughly that much there but add the second start's cost to the 25 windows where the first cold start already succeeds, and the batched path has no in-loop stop. Expected net gain near zero; not built.

**Remaining time on fingers-hard under S:** 67 windows whose first candidate ends between 0.001 and 0.01 run the full schedule (766 s of 1,722 s); 36 windows run a failed candidate first (956 s). Per-process cache loading is ~10 s.

### 2026-11-17 · Per-iteration profile; float32, loose contact tolerance, exact curvature, plateau stop (none adopted)

**Per-iteration profile** (H=100 window, deterministic XLA ops; `scripts/iterprof.py`):

| | Knob | Fingers |
|---|---|---|
| total per iteration | 14.6 ms | 36.1 ms |
| linearize | 5.9 ms | 25.4 ms (dynamics-row Hessian 21.6, constraint `jacfwd` 7.2) |
| line search (4 trials, batched) | 2.3 ms | 5.4 ms |
| search direction | 1.5 ms | 2.6 ms |

- The dynamics are affine in w (controls and contact forces) on knob, fingers and PushBox2d, so the Hww block of the dynamics Hessian is exactly 0; the inequality constraints are linear. `dyn_curvature='x_only'` (`ippas.py`) uses only the x and x-w blocks: same math, fingers 36.1 → 28.7 ms per iteration.
- `--xla_gpu_deterministic_ops=true` nearly doubles fingers' iteration cost (reverse-mode scatter-adds): linearize 26.5 vs 12.0 ms, full iteration 36.8 vs 20.7 ms. Kept on (results reproducible run to run); dropping it is the largest single speedup left, at the cost of determinism.

**Solo evaluations** (same sets as above; `results/SPD_s5_xonly.jsonl, SPD_s6_f32.jsonl, SPD_s7_saptol.jsonl`); per iteration on fingers: x_only 28.7 ms, + float32 MJX in planning 22.9 ms, + contact-solver tolerance 1e-3 (default 1e-5) 26.2 ms. Verification stays float64 under the true law.

| Variant | Knob | PushBox2d | Fingers-hard | FCK |
|---|---|---|---|---|
| S | 10/10 · 0.0002 · 186 s | 6/6 · 0.0004 · 196 s | 21/24 · 0.0021 · 1732 s | 1/1 · 64 s |
| S + x_only | 10/10 · 0.0005 · 235 s | 4/6 · 0.0003 · 492 s | 22/24 · 0.0033 · 1672 s | 1/1 · 144 s |
| + float32 | 10/10 · 0.0001 · 250 s | 5/6 · 0.0008 · 465 s | 14/24 · 0.0009 · 1811 s | 1/1 · 362 s |
| + contact tol 1e-3 | 10/10 · 0.0004 · 241 s | 6/6 · 0.0008 · 346 s | 13/24 · 0.0009 · 2187 s | 1/1 · 242 s |

- float32 and the loose contact tolerance lose a third of fingers-hard: planning-model error moves plans off what the true law does, so more windows need fallback starts and the faster iterations are spent on more of them.
- x_only is mathematically identical, yet rounding differences flip outcomes (PushBox2d seeds 0 and 4 fail, fingers seed 4 succeeds) and total time does not drop. Outcome noise from a reformulation is as large as the per-iteration gain. Not adopted; flag kept (`--curv`), as are `--f32` and `--sap-tol`.

**Plateau stop** (accept a candidate once its true-law miss is ≤ 0.01 and a phase improved it by < 10%), simulated on the per-phase probes of `SPD_s4probe.jsonl` (`scripts/plateau_sim.py`): saves 7–8% of iterations, but stops 7 final fingers windows with a miss above 0.005 (the near-tolerance landing the 0.001 stop tolerance was introduced to avoid). Restricted to non-final windows: 5% of iterations, less of wall time. Same size as the dropped abandon rule; not built.

**Conclusion:** within deterministic float64, the solver-level levers are exhausted; remaining time is the number of phases and fallback starts per window (see above). The one large lever left is the determinism flag.

### 2026-11-17 (later) · Deterministic ops off; halved iteration caps with full-cap escalation (S2)

Deterministic XLA ops are now off by default (`spd_run.sh`; `DET=1` restores them). Results are a rate: two identical runs of S gave fingers-hard 21/24 and 18/24.

**Measurements** (no deterministic ops):
- Exact `x_only` curvature: only 8% per fingers iteration (24.4 → 22.4 ms). PushBox2d seed 0 failed in all 4 runs with it and none of 3 without. Rejected.
- Racing candidates in one vmapped solve (`scripts/batchcost.py`): batch of 2 costs 2.2×, batch of 3 2.9× a single solve per iteration. A 100-step window already fills the GPU. Rejected.
- In-loop true-law check (`scripts/stopfn_cost.py`): 32 ms (knob) / 39 ms (fingers) each time the plan-model gate passes, i.e. +6–8 ms per iteration at every 5. Now every 10.
- Phases almost never converge on fingers and PushBox2d: 148/150 and 149/150 fingers phase-0/1 runs end at the 101-iteration cap. Time is proportional to the caps.
- Knob, per process: ~8 s loading the cached solve program, ~7 s tracing the true-law rollout, ~5 s constructors; paid once per task process.

**Solo evaluations** (`results/SPD_{nd1,nd2,e1..e3,f1,f2,g1,g2}.jsonl`), success · total time:

| Variant | Knob | PushBox2d | Fingers-hard | FCK |
|---|---|---|---|---|
| S, no det. ops (2 runs) | 10/10 · 164 s | 6/6, 6/6 · 148 s | 21, 18 /24 · 1151–1282 s | 77 s |
| + check every 10, caps ×0.5 (2 runs) | 10/10 · 117 s | 4/6, 4/6 | 20, 20 /24 · 584 s | 75 s |
| **+ full-cap escalation (S2, 2 runs)** | **10/10 · 117 s** | **5/6, 5/6 · 205 s** | **23, 21 /24 · 832–857 s** | **64–67 s** |

- `--cap-escalate`: a window whose candidates all miss at halved caps is re-solved with full caps (caps are a runtime argument, no recompile). It recovers PushBox2d seed 4 (0.069 → 0.0002) and fingers success.
- Remaining loss: PushBox2d seed 0. With full caps it passes at 0.0098 (tolerance 0.01); under S2 its third window ends at 0.0124 even after escalation and the seed ends at 0.025, in both runs.
- Totals over the set: 1540 s (S) → 1246 s (S2), −19%; fingers −30%, knob −29%; PushBox2d slower (+39%) because many of its windows miss at first and escalate.

### 2026-11-17 (evening) · After S2: escalation policy, host overhead, start order (nothing adopted)

**Escalation policy** (`--esc-diag` run, `results/SPD_h1_escdiag.jsonl`, `scripts/esc_sim.py`: every candidate logged at both cap levels). The closest half-cap miss does not predict rescue: PushBox2d windows are rescued from half-cap misses of 0.012, 0.038 and 0.22, fingers windows mostly by a candidate that was not the closest. Any skip cutoff or "closest candidate only" loses rescues; "closest first" saves 4–9% of escalation time (~1% overall). S2's escalation is kept as is.
- PushBox2d detail: in seeds 0, 1, 4, 5 the final 20-step window and its 10-step split end at exactly the same miss for every candidate at both cap levels (e.g. 0.0248). The final window cannot change it; the error is set upstream.

**Host overhead** (`scripts/walltime.py`, `callcost.py`, `rollcost.py`; knob seeds 0–5 in one process, 46 s). Solves 30 s (~9 s of it the one-time program load), true-law rollouts 12 s (mostly one-time tracing and per-length compiles; steady state 34 ms per 100 steps knob, 42 ms fingers), constructors 3 s. A solve call has no fixed cost (cap 0: 7 ms). Iterations in real windows cost ~16 ms on knob vs 9.4 ms from rest: contact is active, so each step's SAP solve runs more inner iterations and is differentiated through. No host-side waste above ~5% (the true-law re-rollout of a plan the in-loop check already verified).

**Start order / warm padding.** Actuators are velocity servos (force = kv(u − q̇)), so zero-control padding of the warm start already holds the pose. Upper bounds for perfect candidate ordering on fingers: ~9% (three-candidate windows) plus ~10% (skipping a failing warm start); nothing in the logs predicts either, and two-run noise (±3 seeds) cannot resolve gains this size. Not pursued.

**What is left** (corrected below): ~15–20 s of per-process startup (program loading, rollout tracing).

**Correction, same day: the contact solve is already differentiated implicitly.** `mjx/_src/solver_sap.py` `_solve` carries a `custom_jvp`: one Newton solve, then a Cholesky solve with the SAP cost Hessian at the solution; the while loop is never differentiated, and the second-order (Hessian) rows touch only `dynamics`, which takes the forces as given.
- SAP velocity warm start (`sap_warmstart`, commit f2fdc58; now `wvcp.py --sap-warm`): steady-state knob iterations 20.0 → 18.9 ms (−5%). Not evaluated further.
- Per-iteration breakdown without deterministic ops (`scripts/iterprof.py`): knob 13.3 ms = linearize 2.5 + 4 line-search trials 1.6 + search direction 1.3 + **~8 ms unaccounted**; fingers 23.9 ms = 7.7 + 2.4 + 5.2 + **~8.6 ms**. A fixed ~8 ms per iteration independent of problem size points to control flow / kernel launches in the IP-PAS while loop (state-machine passes, `lax.cond` branches). XLA command buffers for WHILE/CONDITIONAL: 13.3 → 12.7 ms, no real gain.

### 2026-11-17 (night) · GPU trace: launch-bound, not sync-bound; Triton GEMM back on, small-matrix linear algebra (adopted, −18%)

**Trace** (`scripts/gputrace.py` with `jax.profiler`; `tracenest2.py` maps each while/cond thunk to host time, host syncs, launches and the GPU time of the kernels it launched; `tracekern.py` by kernel). One knob solve, 25 iterations:
- ~5,600 kernels and ~2,200 host launches per iteration, median kernel ~1 µs, while host launch cost is ~3–5 µs each. GPU busy ~11 ms of ~24 ms (profiled). The solve was **launch-bound**.
- ~155 host syncs per iteration (data-dependent loop exits). 87 of them amortized in the in-loop stop check: its true-law rollout is 100 sequential SAP solves, and 30 ms of each rollout was single-matrix cuSOLVER Cholesky calls (`getrf_wo_pivot`, ~45 µs each, inside the Newton loop).
- Most launches were tiny library calls: cuBLAS matmuls (Triton GEMM was disabled), cuSOLVER Cholesky and triangular solves on nv×nv matrices (nv = 3 knob/FCK, 5 PushBox2d, 7 fingers), and the KKT stage LUs.

**What was tried** (per iteration from a rest start without the stop check, `scripts/flagtime.py`; results compared with the original trajectory):

| Change | Knob ms/it | Fingers ms/it | Result vs original |
|---|---|---|---|
| Before | 9.91 | 20.71 | — |
| Triton GEMM on | 8.71 | 18.07 | 1e-12 / 3e-10 |
| + small-matrix linear algebra in SAP | 7.84 | 17.79 | 1e-12 / 3e-10 |
| + same in `forward.implicit` | 7.68 | 17.97 | 1e-12 / 3e-10 |
| SAP Newton loop peeled into a fixed-count masked loop (no syncs) | 7.85 | 18.02 | identical |
| + fixed-trip SAP line search | 8.05 | 18.16 | 3e-5 / 5e-10 |
| + XLA command buffers for WHILE/CONDITIONAL | 8.05 | 18.49 | — |
| `xla_gpu_enable_cublaslt=false` (instead of Triton) | 9.38 | 21.17 | — |
| Equality Jacobian with only nx+nu tangents (forces: known identity block) | 7.81 | 18.68 | 3e-10 |

- Removing host syncs does not pay: once launches shrink, fingers is GPU-bound (15.5 ms of GPU work per 18 ms iteration). Peeling, fixed-trip line search and command buffers were dropped, and the IP-PAS state machine was left as is (its own branches cost ~25 syncs per iteration).
- The reduced-tangent Jacobian computes the shared forward pass twice; batched tangents are nearly free at this size. Reverted.
- Rollout (100 true-law steps): knob 33 → 19 ms, PushBox2d 35 → 27 ms, fingers 41 → 47 ms. The unrolled 7×7 path is slower when unbatched, but it is faster per iteration (18.45 → 17.97 ms), so the threshold stays at nv ≤ 16 for all tasks.

**Code changes** (default on):
- `trajopt/_src/fatrop_ref/ippas.py` `compile_options()`: Triton GEMM stays on. It is disabled only when `XLA_FLAGS` contains `--xla_gpu_deterministic_ops=true`, which cannot compile Triton's f64 GEMM; `DET=1` still reproduces runs bit for bit. Also used by `solve_many` in `ippas_lifted_multiple_shooting.py`.
- `mjx/_src/small_la.py` (new): Cholesky, Cholesky solve and the small products as unrolled elementwise ops for n ≤ 16, so XLA fuses them; library routines above that. Checked against the library on CPU: values to 1e-15, and gradients and Hessians through a symmetric matrix to 1e-18. A raw gradient with respect to A splits differently between the two triangles, as for any one-triangle factorization. Used in `solver_sap.py` (the mass-matrix factor, Delassus estimate, gradient, Hessian, Newton step, line-search derivatives and the implicit-differentiation rule) and in `forward.implicit`.

**Evaluation** (S2 recipe, two runs, `results/SPD_j1_gpu.jsonl`, `SPD_j2_gpu.jsonl`). J1 includes cold compiles, because changed source invalidates the export cache; J2 has warm caches.

| | Knob | PushBox2d | Fingers-hard | FCK | Total |
|---|---|---|---|---|---|
| S2 (G1 / G2) | 10/10, 120 / 117 s | 5/6, 208 / 205 s | 23, 21/24, 832 / 857 s | ok, 64 / 67 s | 1224 / 1246 s |
| J1 / J2 | 10/10, 141 / **80 s** | 5/6, 394 / **197 s** | 22, 22/24, 1027 / **651 s** | ok, 199 / 79 s | 1761 / **1007 s** |

Quality unchanged: PushBox2d fails seed 0 as before, and fingers 22 and 22 is within the 18–21–23 run-to-run spread. Warm-cache time is −18% overall (knob −32%, fingers −23%, PushBox2d −4%, or −17% excluding seed 0). FCK is a single seed whose path changed (+12 s).


### Archived: one-shot recipe M5 and its results table (current state until 2026-11-16)


```python
D = {'smoothing': 1, 'iters': 100, 'hess': [1, 0, 0]}                         # discover (P3)
P = {'smoothing': 1, 'iters': 100, 'hess': [1, 0, 0], 'mu_min': 1e-4,
     'mu_init': 1e-3, 'accept': True}                                         # polish, warm barrier (P4)
Hk = lambda m: {'smoothing': m, 'iters': 50, 'hess': [1, 0, 0], 'mu_min': 1e-4,
                'mu_init': 1e-4, 'accept': True}                              # walk eps -> 0 (P2)
IppasLiftedMultipleShooting(task, gauss_newton=False,
    far_field_margin=0.01, velocity_bound=5.0,                                # P1, P2
    match_lookahead=True,                                                     # P2
    best_tol=0.01,                                                            # P5
    starts=[{'mu_init': 0.1}, {'mu_init': 1e-3},
            {'mu_init': 0.1, 'smoothing': 10},
            {'mu_init': 1e-3, 'u_noise': (0.05, 1)},
            {'mu_init': 1e-3, 'u_noise': (0.05, 2)}],                         # P4
    smoothing_schedule=[D, P, Hk(0.1), Hk(0.01), Hk(0.001)])
```

**Option reference**
- `hess` holds the curvature weights of the (dynamics, consistency, inequality) rows.
- `accept` marks a continuation phase.
- `starts` overrides keys of the first phase. `u_noise: (scale, seed)` adds seeded Gaussian noise to the initial controls (in control units; 0.05 was used everywhere).
- After `solve`, `start_used`, `start_summary` and `start_results` (every start's plan) are available for diagnosis.

**Cost**
- Every phase shares one compiled program.
- The starts run sequentially, so cost is about 5× one solve; batching them is open (under `vmap`, IP-PAS's `lax.cond` branches become selects that run every branch, which may cancel the gain).
- The method never takes a second derivative through SAP.

#### 3. Current results (true dynamics, single runs)

Success means the goal error under the unsmoothed law is below 0.01.

| Task (seeds) | Init | Plan reaches goal | True law, open-loop | True law, TVLQR | Median time |
|---|---|---|---|---|---|
| PushSphere2d (5) | interp. | 5 | **5** | 5 | 24 s |
| AllegroBallTable (20) | interp. | 20 | **20** | 20 | 20 s |
| PushSquareKnobTable (40) | interp. | 40 | 5 | **34** | 23 s |
| FingersSphere2dRandomized (24) | hold | 22 | **23** | 23 | 67 s |
| **Harder tier** | | | | | |
| PushSphere2dHard (20): ball anywhere on a 0.15–0.45 m annulus | hold | 20 | **20** | 20 | 101 s* |
| AllegroBallTableHard (20): ±(30–90)°, ±1.5 cm, 30 steps | hold | 20 | **20** | 20 | 243 s* |
| PushSquareKnobTable (40) | hold | 39 | 7 | **35** | 192 s* |
| FingersSphere2dRandomized (24) | hold | 24 | **24** | 24 | 330 s* |
| FingersSphere2dRandomizedHardLong (24): ±(60–120)°, 200 steps | hold | 16 | **15** | 15 | 383 s* |

\* Harder-tier rows are recipe M5 (`results/hard_M5.jsonl`), run as 5–6 concurrent processes sharing one GPU, so the times are inflated about 3–5× relative to the single-lane rows above, and they include 5 sequential starts. Fingers-hard at 100 steps scored 4/24 (H2O, `hard_HX.jsonl`); it is reported at 200 steps because 100 steps cannot fit a regrasp (§4).

**Sources**
- Rows: `results/all_H2S.jsonl` (circle and Allegro), `results/all_H2O.jsonl` (fingers and knob), `results/hard_HX.jsonl`.
- Harder tasks: `scripts/hard_tasks.py`.
- The randomized fingers reference from the other thread is 96% on the planned goal (IP-PAS at planning smoothing 1e-5, mu_init 1e-3).

**Baselines on the same metric** (from §5)
- Handoff defaults: circle open-loop true replay was not measured. Knob was 0/40 open-loop for the best previous recipe (3PD), and Allegro 9/20.
- The handoff baseline reached the *planned* goal on 30/40 knob seeds, but only 8 of those were physically valid.

#### 4. Open problems

- **Fingers-hard (±60–120°).** At 100 steps rotation plateaus at 50–70°, the single-stroke workspace limit (velocity actuators at ±1 rad/s; joint ranges ±90° and ±100°). At 200 steps the plans regrasp (3–9 contact switches per finger pair). With M5, 15/24 succeed under the true law open-loop. The 9 failures are near-misses; most never pass the consistency test (`fallback1`), and one converged consistently to an off-goal local minimum. More iterations do not help (I), but more independent draws do (N, M5), so the cost of fingers-hard success is solve count. That makes batching the starts the main lever.
- **Knob with an x0-held init.** 39/40 plans reach the goal; 35/40 succeed with TVLQR.
- **Knob execution.** Open-loop is hopeless. TVLQR is a crude raw-coordinate design (Q = diag(1 on q, 0.1 on v), R = 0.01 I) and leaves 6/40 interpolated-init seeds failing. On Allegro the same design breaks plans that open-loop executes fine, so it is a knob-specific lever.
- **Speed.** Five sequential starts cost 5×; they could be batched in one compiled solve, but `vmap` turns IP-PAS's `lax.cond` branches (restoration, line search, the skipped consistency Hessian) into selects that run every branch. GPU nondeterminism flips about 20% of seeds between identical runs on the hardest tasks, so differences of 1–2 seeds are noise.

