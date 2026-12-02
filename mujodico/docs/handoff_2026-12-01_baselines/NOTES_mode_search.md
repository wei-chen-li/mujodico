# Mode-search baselines: CoMET and MCTS+IPOPT (2026-12-01)

Paper: Li & Chalvatzaki, "Contact-Rich Motion Planning via GPU-Parallel Mode Evaluation" (arXiv 2609.21803, CoMET).
No official code ("will be released upon acceptance"), so both methods are reimplementations. MCTS+IPOPT is the
baseline described in the paper's Sec. IV-A. Paper details used here come from the arXiv HTML (Sec. III–IV, Alg. 1,
Table I).

Files (BL = `mujodico/docs/handoff_2026-12-01_baselines`):

- `BL/scripts/methods/mode_nlp.py`: shared mode vocabulary and rules, the mode-fixed NLP (JAX), the warm start, the
  resampling to the task's dt grid, and the optional true-law tracker.
- `BL/scripts/methods/comet.py`: CoMET (Alg. 1) and the batched (vmap) proximal AL Gauss-Newton evaluator.
- `BL/scripts/methods/mcts_ipopt.py`: MCTS (UCT with virtual loss) plus the IPOPT mode-fixed NLP (exact Hessian),
  with process-parallel workers.
- `BL/scripts/methods/ipopt_c.py`: a ctypes binding of IPOPT's C API. It uses the `libipopt.so` (3.14, MUMPS) that
  ships in the venv's casadi 3.8.2 wheel, so nothing was installed (0 files added). cyipopt is not installed. casadi
  `Callback`s cannot supply a sparse exact Hessian without symbolic derivatives, and casadi's nlpsol also needs reverse
  derivatives of g.
- Results: `BL/results/mode_smoke.jsonl`. Logs: `BL/logs/{comet,mcts}_smoke_*.log`. The superseded preliminary rows
  (fixed timing, t_exp = 100, before the fixes below) are in `BL/logs/mode_smoke_prelim_t100.jsonl`.

Usage:

    cd ROOT && source pace_env.sh && export JAX_PLATFORMS=cpu && cd BL/scripts
    python run_baseline.py --method comet --task PushBox2d --seeds 0,1 --label comet_smoke --out ../results/mode_smoke.jsonl \
        --opt s_seed=4 t_exp=300 B=64 pool=64 s_max=1 K_ref=8 t_ref=600
    python run_baseline.py --method comet --task PushT2dHard --seeds 0 --label comet_smoke --out ../results/mode_smoke.jsonl \
        --opt s_seed=3 t_exp=300 B=32 pool=64 s_max=1 K_ref=8 t_ref=300 time_limit=1100
    python run_baseline.py --method mcts_ipopt --task PushBox2d --seeds 0,1 --label mcts_smoke --out ../results/mode_smoke.jsonl
    python run_baseline.py --method mcts_ipopt --task PushT2dHard --seeds 0 --label mcts_smoke --out ../results/mode_smoke.jsonl

## 1. Mode vocabulary and rules (planar pushing)

Each segment has one mode: 0 = free motion, or f = 1..F = the pusher sphere on face f of the object. The faces are
the edges of the outer polygon of the object's MuJoCo box geoms, extracted automatically and listed CCW. PushBox2d
has F = 4. PushT2dHard has F = 8: bar right, top, bar left, bar-underside left, stem left, stem bottom, stem right,
bar-underside right. Each face carries its MuJoCo geom, so the right contact row (bar or stem) is used.

Rules, all from contact geometry:

1. An order starts in free motion.
2. Consecutive segments differ.
3. A face changes to another face directly only if the two faces are adjacent (the pusher slides around a corner).
   Any other face change goes through free motion.

These rules reproduce the paper's admissible counts exactly:

| Object | Orders with S ≤ 6 | Orders with S ≤ 8 |
|---|---|---|
| Box | 601 | 6297 |
| Tee | 2289 | (not checked) |

So the paper's push-T vocabulary is "face contact or free", with no separate sticking/sliding modes. Our pusher is
frictionless (condim 1), so face contact is always "sliding allowed". The paper's planar benchmark (GCS-SDP,
quasi-static, 5.7° friction cone, sticking) is a different mechanical model (deviation D1).

Counts per segment cap s: box 5/17/57/185/601 for s = 2/3/4/5/6; tee 9/33/145/561/2289.

Neighbourhood N_r(m): every order reachable in at most r insert/delete/substitute edits, with every intermediate
order admissible and the segment cap s_cap respected. Orders are visited in enumeration order.

Generic MuJoCo pair vocabulary (sets of active robot-object geom pairs, one pair switching per transition): **not
implemented** (no time left). Section 7 describes what it would need.

## 2. Mode-fixed NLP (shared by both methods)

The NLP is a direct transcription on this repo's contact-implicit dynamics (`trajopt.contact_implicit_transcription`).
The decision input is w = (u, λ), with one frictionless contact row per (pusher, object geom).

Fixing the mode of stage k (the interval [k, k+1]) gives:

- **Free:** λ_c = 0 for all c, and φ_c(x_{k+1}) ≥ 0.
- **Face f** (geom row c*):
  - φ_c*(x_{k+1}) = 0, λ_c* ≥ 0;
  - λ_c = 0 and φ_c ≥ 0 for every other row c;
  - face region at x_{k+1}: m ≤ (p − p0)·t ≤ L − m and (p − p0)·n ≥ 0, with p the pusher centre in the object frame,
    face p0→p1, and margin m = 5 mm.
- **Free → face switch:** the next face's region is also imposed on x_{k+1} of the last free stage. That is the state
  where the first contact force of the segment is applied (time-stepping uses J(x_k)). Without it, the optimiser
  pinned the first contact force at the box corner.
- **Face → face (corner) switch:** the region rows are not doubled, so the pusher can pass the corner.

Constraint rows have fixed positions, and disabled rows are multiplied by a 0/1 mask (the paper's mode masks). All
orders share array shapes, which is what makes vmap over orders possible.

Segment timing follows the paper: "interval durations included in the controls; deterministic near-uniform interval
allocation; optimized time step".

- The N = H stages are split near-uniformly over the S segments.
- Each segment has its own time step h_s ∈ [0.25 dt, 2.5 dt]. It is implemented with an augmented state
  (x, τ, h) and input (u, λ, δ): the stage uses h + δ, δ = 0 is enforced inside a segment, and τ_N = H·dt (the total
  duration equals the task's).
- The stage cost is the task's per-step cost times (h + δ)/dt.
- `timing='fixed'` gives h = dt everywhere.
- The returned plan lives on the variable grid τ_k. It is resampled to the task's fixed dt grid by time-averaging the
  piecewise-constant pusher velocity command over each step (`to_task_controls`).

Objective: the task's own quadratic cost (Q, R, Qf = 80 Q). Violation v = max(||g||_∞, ||[h]_+||_∞) over the dynamics
defects and all mode rows. Merit M = J + μ max(v − ε_feas, 0), with μ = 100 and ε_feas = 1e-3 as in the paper.

Warm start, as in the paper ("the pusher is placed on each scheduled face during each contact segment"):

- The object pose is interpolated from x0 to the goal, advancing only during contact stages.
- In contact segments the pusher sits at the face midpoint plus r·n.
- Free stretches follow the shortest path around the object, inflated by r + 1 cm (visibility graph). A straight
  line put the sphere centre inside the box, which stalled every solver.
- λ = 1 in contact stages.

Contact model inside the NLP:

- The dynamics are the repo's MJX step (`_step_given_efc_force`: mass matrix, joint damping, velocity actuators,
  implicitfast), with the contact force applied along the analytic sphere-box normal (`contact_jac='analytic'`). This
  equals the transcription's `dynamics` to about 1e-16 on the box and 2e-4 on the T (max over 300 random contact
  states).
- The gap rows use the analytic signed distance, which equals MJX efc_pos to about 2e-5 whenever the sphere centre
  is outside the box.
- Why not MJX's own values: MJX's sphere-box distance is flat (zero gradient) once the centre is inside the box. Its
  contact Jacobian is also discontinuous at the face/corner boundary: jacfwd vs finite differences differs by O(100)
  there. Both stalled the evaluators (D4).

## 3. CoMET (`comet.py`)

Algorithm 1 as in the paper:

1. Seed batch F0 = all admissible orders with at most s_seed segments, evaluated with budget t_exp.
2. For s_max rounds: walk the evaluated orders in increasing merit and add unseen orders from each N_r(m) until the
   batch holds B orders. Evaluate the batch. Stop early if no unseen neighbour remains.
3. Re-solve the K_ref best feasible orders with budget t_ref.
4. Return the best refined feasible order (lowest J), or the lowest merit if none is feasible.

Evaluator (the paper uses a GPU primal-dual proximal AL-DDP, one candidate per CUDA warp). Here it is
`BatchedALDDP(shooting='gn')`, vmapped over a chunk of `pool` orders:

- **Iterate:** multiple shooting over (X, W). One augmented-Lagrangian merit covers the dynamics defects
  (y_d·d + ρ/2|d|²), the masked equality rows, and PHR inequality terms.
- **Step:** Gauss-Newton (exact quadratic cost Hessian plus ρJᵀJ for the AL terms). Stage-structured linear algebra:
  block-tridiagonal Cholesky over blocks (w_k, x_{k+1}), i.e. n_x + n_w unknowns per block, as in the paper's
  S_k = H_k + ρI + AᵀA/μ.
- **Damping:** proximal / Levenberg-Marquardt term lm·I. A failed Cholesky or no merit decrease rejects the step
  (lm ×10); an accepted full step gives lm ×0.3.
- **Projection:** W is projected onto the box bounds (u bounds, λ ≥ 0).
- **Line search:** parallel over α ∈ {2^0, …, 2^-15}.
- **Multipliers:** updated every 10 iterations. ρ0 = 1e4, ρ ×3 when the violation did not halve, ρ_max = 1e7.
- **Budget:** t_exp / t_ref count these iterations.

Variants that were tried and kept as options, all on PushBox2d seed 0 with 4 test orders × 300 iterations:

| Variant | Result |
|---|---|
| Classical AL-iLQR with nonlinear rollout (`single`) | Stalled at v ≈ 1e-2 |
| Riccati SQP step + ℓ1 merit (`multiple`) | Stalled at v ≈ 1e-2 to 8e-2 |
| Riccati SQP step + AL merit (`sqp`) | 2/4 feasible |
| AL-GN with ρ0 = 100, ρ ×10 | Exploited the dynamics violation (J ≈ 2, v ≈ 0.1), then stalled |
| **Default `gn`, ρ0 = 1e4, ×3** | 2/4 orders feasible (v ≤ 1e-6), 1 at v = 2e-3, 1 at 2e-2 |

IPOPT solves the same NLPs to 1e-8 in 1–5 s each on the box. The budget-limited GN evaluator is weaker per order
than IPOPT, and it reaches lower feasibility than the paper's evaluator reportedly does.

## 4. MCTS+IPOPT (`mcts_ipopt.py`)

From the paper: UCT with c = 0.8, virtual loss, random rollouts, reward J_best/Ĵ if feasible and 0 otherwise, IPOPT
via CasADi (MUMPS, exact Hessians), 16 single-threaded processes, 120 s cap.

Our choices where the paper is silent:

- **Tree:** node = order prefix, root = (free,). Actions = the admissible next modes plus STOP, which evaluates the
  prefix itself.
- **Expansion:** one untried action per selection, in random order.
- **Rollout:** uniformly random admissible actions (STOP included) until STOP or s_cap = 8.
- **Repeats:** orders already evaluated are looked up rather than re-solved.
- **Reward:** recomputed against the current J_best at backup.
- **IPOPT settings:** tol 1e-6, max_iter 3000, max_wall_time 30 s per NLP, exact Lagrangian Hessian (block-diagonal
  per stage, jax.hessian of the stage Lagrangian incl. the MJX step), MUMPS.
- **Workers:** 4 instead of 16 (shared login node; D7).
- **Time:** the 120 s cap is on the search wall time. Process start, JIT compile and warm-up are reported separately
  (`build_s`, `compile_s`).

## 5. Budgets (paper vs. used)

| Parameter | Paper (push-T) | Smoke test, CPU | Shrink |
|---|---|---|---|
| Knots | 50 | Task horizon (80 box / 140 T) | (fixed by task) |
| s_seed (F0) | 6 (601 / 2289 orders) | 4 box (57 orders), 3 T (33 orders) | ~10× / ~70× |
| t_exp | 300 | 300 | 1× |
| pool P | 8192 | 64 | (CPU) |
| B | 1024 | 64 box / 32 T | 16× / 32× |
| r | 2 | 2 | 1× |
| s_max | 3 (or 1) | 1 | 3× |
| K_ref / t_ref | 256 / 1500 | 8 / 600 box, 8 / 300 T | 32× / 2.5–5× |
| μ / ε_feas | 100 / 1e-3 | 100 / 1e-3 | 1× |
| s_cap | 8 | 8 | 1× |
| MCTS c / cap / workers | 0.8 / 120 s / 16 | 0.8 / 120 s / 4 | 4× fewer workers |

Evaluator cost on this CPU: about 10 ms per (order × iteration) on the box (N = 80). It scales linearly in batch
size on CPU, measured at 8, 32 and 128 orders. JIT compile takes about 30 s per batch shape.

## 6. Deviations from the paper

- **D1. Mechanical model and benchmark.** The paper evaluates on the GCS-SDP planar-pushing benchmark: quasi-static
  limit surface, 15 mm disc, sticking contact in a 5.7° cone, 50 random start/goal pairs per slider, and plan-level
  success (v ≤ 1e-3 and final pose within 5 mm / 5°). We use our tasks instead:
  - dynamic MuJoCo, frictionless 3 cm sphere pusher with velocity servo, damped slider;
  - success = honest true-law open-loop execution, r ≤ 0.01 (bl_common.judge).

  Face modes therefore always allow sliding, and there are no sticking/sliding sub-modes.
- **D2. Knots = task horizon** (80 / 140 stages at dt 0.05) instead of 50, so plans are directly in the task's
  control convention.
- **D3. Time step per segment, h ∈ [0.25, 2.5]·dt, with total duration fixed to H·dt.** The paper's "benchmark
  duration bound" value is not given. Execution resamples the variable-step plan to the fixed dt grid, which
  introduces a model mismatch on top of the true-law mismatch. `timing='fixed'` turns this off. On four box orders
  with IPOPT, `segment` gave lower J (18 vs. 25–35) and much lower plan goals, but not better open-loop execution.
- **D4. Contact geometry in the NLP is analytic.** It uses the sphere-box signed distance and its normal, applied
  inside the repo's MJX step, instead of MJX's efc_pos / efc_J (see §2). The values agree to about 1e-16 (box) and
  2e-4 (T). The change only removes the saturation and discontinuities that stalled both solvers.
- **D5. Added rows the paper does not state:**
  - a 5 mm face-end margin;
  - the next face's region imposed on the last free state before contact;
  - the face → face corner passage.

  These are modelling choices for the sphere pusher. The paper's face modes keep the pusher on the face by
  construction.
- **D6. Evaluator.** Batched AL Gauss-Newton with block-tridiagonal Cholesky (multiple shooting), not a Riccati DDP
  (§3 lists the variants tried). No mixed precision, no warp-level pool (chunks of `pool` orders on CPU), and no
  convergence-based stopping (always t_exp iterations; the paper's tolerances are not given). ρ / μ schedule and
  proximal values are our choices, since the paper does not specify them.
- **D7. MCTS+IPOPT parallelism and settings.** 4 workers instead of 16 (shared node: load average 45–55 on 16 cores
  during the smoke tests, caused by other sessions). IPOPT is called through ctypes on casadi's bundled libipopt,
  not via CasADi's nlpsol; the solver, MUMPS and the exact Hessian are the same. Per-NLP wall cap is 30 s. Rollout
  policy and expansion are our choices.
- **D8. CPU budgets** (§5): s_seed 4 (box) / 3 (T) instead of 6, B 64 / 32 instead of 1024, s_max 1 instead of
  3, K_ref 8 instead of 256, t_ref 600 / 300 instead of 1500. The T run also had time_limit = 1100 s, which was
  not reached.
- **D9. `ref_fill=True`.** If fewer than K_ref orders are feasible after exploration, the refinement set is topped up
  with the best-merit infeasible orders. The paper refines only feasible ones, which with the shrunk budgets often
  left only the trivial free / single-face orders.
- **D10. Optional true-law tracker (`track=True`, default False).** It is not part of either method. It is the
  body-frame deadbeat tracker of `handoff_2026-12-01_pop/scripts/xfer_pusht.py`, applied to the planned body-frame
  pusher point and contact force, run under the honest law and recorded open loop. Every row records the judge of
  the non-selected execution in `info.alt_tracked_*` (or `info.alt_openloop_*`).

## 7. What a full run needs

- **CoMET at paper budgets needs a GPU.** On this CPU the evaluator costs about 10 ms per order-iteration (box,
  N = 80) and roughly 2× that on the T (N = 140), with no batching gain. At paper budgets:
  - box: 601 seed orders + 3×1024 neighbours, × 300 iterations, + 256 × 1500 refinement ≈ 1.5e6 order-iterations
    ≈ 4 h CPU per seed;
  - T: 2289 + 3072 orders ≈ 2e6 order-iterations ≈ 11 h CPU per seed.

  On an H100/H200 the vmapped evaluator should batch (not measured). Run `JAX_PLATFORMS=cuda` with `pool` around
  1024 to 8192. Watch memory: about (nx + nw)² × N doubles per order for the block matrices, roughly 3 MB per order
  for the T.
- **MCTS+IPOPT** is CPU-bound by design. Use 16 workers on a dedicated node (paper) with the 120 s cap. The IPOPT
  exact Hessian of the MJX step is the main cost: about 90 ms per Hessian call on the T (N = 140), and the first call
  per worker includes about 25–70 s of JIT compile (excluded from the 120 s). On a dedicated node, expect about
  3–10 s per box NLP and 10–30 s per T NLP. `hessian='limited-memory'` is available but is not the paper's setting.
- **Suite:** `run_baseline.py --suite planar_push` (PushBox2d seeds 0–5, PushT2dHard seeds 0–5) for each method.
  Report both `r` (open loop, the method as published) and `info.alt_tracked_r` (with the tracker), or run with
  `--opt track=true` and a separate label.
- **Not done: generic MuJoCo vocabulary** for gripper / Allegro tasks. A mode would be a set of active
  (robot geom, object geom) pairs from a short per-task list, with one pair switching per transition. The same
  `ModeNLP` structure applies, with these changes:
  - gap rows = MJX efc_pos per pair (or the analytic distance where available);
  - force rows per pair (frictional pairs need the pyramidal / elliptic complementarity of the contact-implicit
    transcription, with the tangential rows fixed to sticking or sliding as well);
  - no face-region rows.

  The analytic contact normal of D4 has no direct analogue for meshes and capsules, so the MJX Jacobian
  discontinuities seen here would return.

## 8. Smoke results (`BL/results/mode_smoke.jsonl`, honest judge, CPU login node)

The node was heavily oversubscribed: load average 45–60 on 16 cores, from other sessions' runs. All wall times are
inflated, roughly 2–4× (CoMET box seed 0 took 1004 s, seed 1 took 282 s, with the same work).

How to read the table:
- **r / r_half:** honest judge at dt and at dt/2, open loop, i.e. the method as published (D10).
- **tracked r:** `info.alt_tracked_r`, the same plan executed with the true-law tracker.

| Method | Task | Seed | Best order | J | v | Plan goal | r | r_half | Success | Tracked r | Solve s | Orders evaluated (feasible) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| MCTS+IPOPT | PushBox2d | 0 | free,f3,f2,free,f4 | 17.8 | 3e-8 | 0.011 | 0.481 | 0.107 | no | 0.135 | 205 | 32 (21) |
| MCTS+IPOPT | PushBox2d | 1 | free,f2 | 22.3 | 3e-7 | 0.0017 | 0.399 | 0.038 | no | **0.0072** (success, not robust) | 172 | 29 (16) |
| MCTS+IPOPT | PushT2dHard | 0 | free,f7,free,f5,f4,f5,free,f8 | 179.7 | 3e-4 | 0.33 | 3.28 | 2.85 | no | 0.407 | 273 | 18 (10) |
| CoMET | PushBox2d | 0 | free,f4,free,f2 | 32.1 | 7e-6 | 0.095 | 0.066 | 0.083 | no | 0.099 | 1004 | 121 (24) |
| CoMET | PushBox2d | 1 | free,f3,free,f2 | 42.6 | 1e-4 | 0.125 | 0.243 | 0.134 | no | 0.135 | 282 | 121 (23) |
| CoMET | PushT2dHard | 0 | free,f6,free | 662.7 | 8e-7 | 3.00 | 2.87 | 2.94 | no | 3.07 | 587 | 65 (3) |

**Open-loop success is 0/3 for both methods.** For comparison, `smoke_lms` (LMS+IP-PAS) on the same box seeds:
r = 0.197 and 0.016, also 0/2.

### Timing breakdown

- **CoMET per seed:** seed batch / round 1 / refinement, in seconds.

  | Run | Seed batch | Round 1 | Refinement | Compile |
  |---|---|---|---|---|
  | Box seed 0 | 451 | 360 | 171 | — |
  | Box seed 1 | 142 | 110 | 30 | — |
  | T seed 0 | 368 | 140 | 65 | about 30–60 s per batch shape |

- **MCTS:** 120 s search cap. Before it: worker spawn plus JIT warm-up, 51–56 s on the box and 125 s on the T
  (`build_s`), plus the honest judge of both executions. Median IPOPT time per NLP (under load) was 9–11 s on the
  box and 30 s on the T, where the median NLP hit the 30 s wall cap.

### What the smoke tests show

1. **Both pipelines run end to end** and return feasible mode-fixed plans (v ≤ 1e-3) in the task's control
   convention.
2. **Plans that reach the goal in the model do not execute open loop under the honest true law.** Examples:
   plan goal 0.0017 gives judged r = 0.40 (MCTS box seed 1), and plan goal 0.011 gives r = 0.48. The causes are:
   - frictionless sphere pushing is open-loop unstable;
   - hard-contact model vs. SAP true law;
   - with segment timing, resampling from the variable to the fixed time grid.

   With the tracker, MCTS box seed 1 succeeds at dt (r = 0.0072), but not at dt/2.
3. **IPOPT solves individual mode-fixed NLPs much better than our budget-limited GN evaluator.** IPOPT finds
   feasible solutions for most short orders in seconds. The GN evaluator after 300 iterations has only 3 of 65 T
   orders and 24 of 121 box orders feasible. Its feasible set is dominated by trivial orders: on the T the best is
   (free, f6, free) with J = 663, which barely moves the object.

   CoMET's premise is that a cheap budget-limited solve ranks orders well. Here, the evaluator's feasibility rate,
   rather than the search, is the binding limit (D6). This is not a verdict on CoMET at paper budgets with its own
   AL-DDP.
4. **MCTS+IPOPT evaluated only 18–32 orders in 120 s with 4 workers.** The paper reports 324–402 with 16 workers on
   50-knot NLPs. The ratio is consistent with 4× fewer workers, 2–3× longer NLPs, and node load.

### Tried and rejected during development (PushBox2d seed 0 test orders)

| Change | Problem / outcome |
|---|---|
| MJX gap / Jacobian | Stalls (D4) |
| Straight-line warm start | Sphere inside the box, stalls |
| Classical / Riccati AL-iLQR variants | §3 |
| ρ0 = 100 | Exploits the dynamics |
| `timing='fixed'` | Feasible but higher J; open-loop r 0.04–0.34 with IPOPT on 5 box orders |
| No face-end margin / no next-face rows | Contact pinned at the box corner kink and stalled |

The preliminary CoMET rows are in `BL/logs/mode_smoke_prelim_t100.jsonl`: fixed timing, MJX contact model,
t_exp = 100 or 300 without ref_fill, and before the face-region / analytic-contact fixes. They returned the trivial
orders (free) and (free, f1, free), judged r = 0.40 / 0.53.

