# NOTES: R2P (relax, round, polish), run log — HANDOFF_relax_round.md

User decisions (2026-12-01, confirmed before work started): judge = judge-only friction gate (TGATE=0.5 TGATE_SCOPE=true)
+ consistent true step (TRUE_STEP=sap) for hard tasks, base law for old 2D tasks; hand-off as initialization OK;
proximal term in the polish (F3-iv) OK as a fallback; aligned / planar stand-ins for E3 OK.

Compute: H100 7459242 (E0 / E2 relaxations), CPU node 7459243 (24 cores, rounding), H100 7459431 (E1 track).

## Scripts
- `scripts/pop_models.py`: M1a `pinch_lift` (+ witness). Witness feasible at N = 10 / 15 / 25 (viol 3e-17).
- `scripts/pop_root.py`: contact_root.py generalized (model object, --max-iter early stop, mode first/second moments ML / MM).
- `scripts/pop_round.py`: contact_modes.py generalized to mode groups; samplers indep / joint; uniform-prior ablation; plan classifier.

## E1 (push-T hand-off, A-T model) — started 2026-12-01

### E1.1 Parameter map PushT2dHard (extra_tasks.py `_T_XML`) -> A-T (`scripts/pop_models_pusht.py:push_t_mj`)

Verified by reading `_T_XML` (caller's reading confirmed):

| item | MuJoCo task | A-T model |
|---|---|---|
| T geometry | bar box half (0.12, 0.03) at y=+0.06, stem half (0.03, 0.09) at y=-0.06, body origin = hinge | SPOT T with l = 0.06: x1..x4 = -0.12, -0.03, 0.03, 0.12; y1 = -0.15 (= -2.5 l), y2 = 0.03, y3 = 0.09 (dc = 2.5 from the JOINT, not the COM; COM is at y = +0.0086) |
| pusher | sphere r = 0.03, condim 1 (frictionless) | pusher CENTRE on the T inflated by r; concave corners under the bar: faces 3, 4, 6, 7 shrunk by r; face extents shrunk by eta = 5 mm; frictionless (tangential force 0 per mode, as SPOT) |
| object law | slide x/y damping 20, hinge damping 0.4, no ground; mass 2.52 kg (density 1000), I_z ~0.0197 about the joint | quasi-static viscous: ds = dt R F / 20 (world, joint), sin(dyaw) = dt (p x F) / 0.4 with p the pusher centre (tau about the joint; frictionless so p x F = contact x F); lags ignored (m/20 = 0.126 s, I/0.4 = 0.049 s) |
| actuator | velocity servo kv = 10, ctrl in [-0.5, 0.5] m/s per axis, pusher mass 0.113 kg (lag 0.011 s) | command u_k = (w_{k+1} - w_k)/dt + R_k F_k / kv (steady pushing: kv (u - v) = F), boxed to +-0.5 per axis (degree 2). Implied max pure push: v_T = u/3 <= 0.167 m/s |
| cost | Q = 5 (x^2+y^2) + 0.5 yaw^2 (+ 0.01 / 0.001 on object velocities, dropped), R = 0.01 |u|^2, per 0.05 s step, no dt weighting, Qf = 80 Q | per abstract stage M = dt/0.05 copies of Q(x_{k+1}) + R |u_k|^2, last stage + 80 Q; yaw cost exact via an extra state th (th' = th + fs, fs = sin of the step rotation, error ~dyaw^3/6 per step); whole cost x 0.1 (cscale) |
| horizon | H = 140, dt = 0.05 (7 s) | N = 28, dt = 0.25 (M = 5); the plan covers the full 7 s |
| start | pusher (-0.1, -0.2); T: rng = default_rng(seed); (x, y, yaw) = rng.uniform([0.1, 0.05, -2.6], [0.3, 0.25, 2.6]) | identical draw (`seed_kw`); pusher start mapped into the T frame as p_0 |
| success (judge) | lfddp_v `true_goal` = terminal state cost with Q (incl. the velocity weights) under the true law < 0.01; judge = BASE law (user decision for old 2D tasks) | — |

Deviation from "approach handled by XFER only": SPOT's push_t has no free mode (the pusher is always on a face). A-T adds
a 9th mode FREE (force 0, pusher position unconstrained, may pass through the T in the model) so the approach from the
real pusher start and face changes are inside the plan with the speed bound, and k-independent rows suffice (pop_round's
`solve_modes` ignores `stage_ineq_k`). XFER routes every free / face-switch segment around the inflated T.
State x = (rc, rs, sx, sy, px, py, th) (7), input u = (fc, fs, Fx, Fy, lam1..9) (13); implied per-mode rows
(lam_i (p - face_i) = 0, lam_i F_t = 0, lam_i lam_j = 0) instead of SPOT's summed rows. Witness (free approach, push on
the stem bottom, free, turn on the right end, idle) checked with incumbent.generic_report: viol <= 7e-16 at N = 20 / 28,
seeds -1, 0, 4.

Hook (caller's file): appended 3 lines at the end of `scripts/pop_models.py` (try: import pop_models_pusht;
register(module)), which wraps `make` so `push_t_mj` / `push_t_mj_easy` get the seed. Nothing else in pop_models changed.
- `scripts/pop_mroot.py`: many seeds in one process via tap `ipm_mpc.MPCSolver` (x0-pinned chain, build + JIT once, set_x0 per seed).
  pinch models are cube-relative (cube starts at y = 0, the seed moves the wrist start) so the seed enters x0 only.
- `scripts/xfer_grip.py`: XFER + P0 for pinch plans -> GripperCubeLift* controls (planar reduction: pinch plane = world y-z
  through the cube, wrist yaw 0, wrist x moved while the pads are above the cube); honest or base law; dt/2 check (fine_tc).
- `scripts/pol.sh`: fpjmr quick under the honest law on GPU (+ XFLAGS, e.g. --from-us for P1 / P2).
- M1b `pinch_tilt` in pop_models.py (cube tilt, cube-frame pad points / forces, two bottom corners). Witness feasible
  (1e-17). Needed a per-step cube displacement bound so every x_k variable appears in its stage (tap clique builder).
  Merged-cover cliques: M1a max 15, M1b max 17 variables (push_t 12).

## E0 (2026-12-01, H100 7459242 + CPU node)

### E0-a: reproduce push_t / push_box N = 30, default x0 (HP0)
| | push_t | push_box | paper (H100) |
|---|---|---|---|
| lower bound | 6.098690 | 11.979037 | 6.09869 / 11.97890 |
| IPM solve s (its) | 7.5 (35) | 2.5 (38) | 6.1 / 2.3 |
| jit / setup / build s | 39 / 31 / 32 | 62 / 8 / 7 | |
| sieve + facial s | 338 | 67 | 305 / 46 |
| wall (whole script) | 9.0 min, 14.7 GB host | 2.6 min | |
| mode rounding (contact_modes.py, 8 workers, 300 s budget) | 6.25218 in 28 s (gap 2.45%) | 12.01823 in 112 s (gap 0.33%) | 1.5-6.9% / 0.01-0.26% |

**HP0 passes.** Push T rounding beats the paper's best known 6.25893. Setup (sieve + facial) dominates a single root:
6 min of 9 for push_t. Per-seed roots must avoid it -> pop_mroot.py (x0-pinned chain compiled once).

### Transfer sanity check (E3 machinery, no relaxation): M1a witness -> GripperCubeLiftAligned, P0 (no polish)
The hand-written M1a lift (move over the cube, descend, close, squeeze-lift 8 cm, hold), sent through xfer_grip.py:
honest judge (TGATE 0.5 true-law only + TRUE_STEP=sap): **4/4 solved (s0, 3, 4, 5), final metric ~4e-4, and 4/4 robust at
dt/2** (fine_tc, ~9e-4). So a feasible abstract held-lift plan transfers by open-loop servo targets with no polish.
(A first base-law batch mixed coordinate conventions and is void: results/e3/p0_wit_invalid_mixedcoords.jsonl; rerun pending.)

### E1.2 Runs so far (node atl1-1-03-011-3-0, H100, job 7459431)

- REL via `scripts/pop_root.py` (sieve + facial) on push_t_mj N=28: N=4 smoke took 293 s (sieve 116 s, IPM jit 50 s,
  9.6 GB); N=28 seed 0 still in the sieve after 23 min at 30 GB RSS and 12 cores -> killed. Switched REL to
  `scripts/pop_root_mpc.py`: one x0-pinned build (tap `ipm_mpc.MPCSolver`, merged 'auto' cover, as
  paper_runs/contact_mpc.py), `set_x0` per seed (all seeds differ only in x0). N=4 check: seed 0 lb 6.8743 vs sieve
  path 6.8738. N=28: build 72 s (chain 17 s, setup 11 s, jit 36 s) once, then 16-19 s per seed (status mostly
  'nonfinite' / 'lb_stall' at 43-52 its: moments used anyway). No sieve / facial in this path.
- Baseline V14 rerun, PushT2dHard s0-29, base-law judge (lfddp_v true_ok, true goal < 0.01): **30/30** (stored 29/30;
  seed 4 solved this time in 488 s). Times inflated 2-5x vs stored (sieve root run shared the CPU): not usable for
  the time comparison; rerun at the end under the same load as the R2P polish arms.
- A-T v1 (`push_t_mj`, one FREE mode, position unconstrained): RND+MFX K=16 feasible on every seed so far (seed 0:
  2/16 base candidates feasible, local search to 6.95 vs lb 5.07; seed 1: 6/16, 4.21 vs lb 3.39). Plans reach the goal
  in the model (plan goal <= 1e-3) but they CUT THROUGH THE T: e.g. seed 0 modes 8855500001222230206706787388 (top ->
  under-right-bar in one step = through the bar, 0.12 m fits the speed bound). XFER routing then stretches the plans to
  9-17 s (> 7 s horizon). Signature (section 5): "MFX feasible, P0 path lags the plan" -- here a model hole, not servo lag.
- XFER world-frame tracking (pusher follows the planned WORLD path): P0 goals 1-2.4 on seeds 0, 1, 3, 4: once the T
  lags the plan, the pusher pushes air (yaw error 1.4-1.9 rad). Fixed by BODY-frame tracking (pusher tracks the
  planned contact point on the SIMULATED T, deadbeat with one-step pose extrapolation, plus the planned body force /
  kv): v1 plans seeds 0-5, P0 = 0.043, 0.035, **0.005**, 0.057, 0.031, 0.117 (vs 2.38, 1.96, 0.013, 1.12, 1.75, 0.076);
  pusher error 2-3 mm; remaining error is yaw under-rotation 0.1-0.3 rad (lag at saturated force) and the time overflow.
- A-T v2 (`push_t_mj2`): free mode split into 6 convex free CELLS outside the inflated T (top, right end, pocket right
  {x>=0.06, y<=0}, stem bottom, pocket left, left end); a free step keeps both ends in one cell; a contact step on face j
  starts in face j's cell (faces 3/4 -> pocket right, 6/7 -> pocket left), so no step crosses the T. 14 modes (nu 18).
  Abstract command box 0.45 (margin for the tracker; actuator 0.5). Witness walks the ring of cells (shared vertices),
  pushes the stem bottom, walks to the right end, turns the T: viol <= 4e-16 on seeds 0-29 at N=28.

## E2 (M1a pinch_lift, N = 15, seeds 0-19) — 2026-12-01 midday

### REL (pop_mroot.py, x0-pinned MPCSolver, cover auto, H100 7460224)
- setup 197 s once (build 114, jit 40), then **~14 s per seed** (39-45 IPM its). Every solve ends `nonfinite` (the
  known non-finite tail); bound ~2.7-3.5. Cross-pad mode second moments do not exist (pads are in different cliques),
  so the joint sampler is unavailable; independent sampling only.
- A sieve + facial root of the same model (pop_root.py) was still in facial reduction after > 30 min with 61 GB GPU /
  36 GB host; stopped. The pinned path is the one to use.
- Moments (s0, s7): from step 2 on the marginals favour L on its +y face (0.45-0.6) and R on its -y face (~0.4); mean
  forces = opposed squeeze ~0.5 N with ~mg/2 vertical each; the cube rises to the goal height by step 2-3 (too early:
  the mixture skips the approach). The relaxation encodes the pinch, not its timing.

### RND + MFX (pop_round.py, CPU node, 8 workers per seed)
| variant | feasible plans | LIFT-HELD seeds | note |
|---|---|---|---|
| plain rounding (argmax / sticky / minrun / samples, K 16) | 1/16 per seed, always NONE (cost 117) | 0/20 (s0-2 checked) | mode sequences jump between incompatible modes |
| + **legality repair** (mode adjacency from the model's knot sets by LP; shortest transit path inserted, contact made later) + common delay 0-4 | 6/76, NONE only | 0 | both pads share the wrist height: the far pad must round the cube before the near pad descends |
| + **per-pad delays** (0-4 each) | 20-44 of 356 per seed | **20/20 (HP1 pass)** | best cost 4.57 / 6.70 / 8.84 (levels = steps the cube waits on the table) |
- The repair and delays use only the model's own mode definitions (section 2.2 rule 3), so a generator can apply them.
- Witness modes solve from the relaxation's first moments at cost 13.10 (witness itself 18.18): IPOPT is not the issue.
- Time: 80-150 s per seed for 356 candidates on 8 workers (HP2 target 60 s: not met yet; candidate count is the lever).
- Gap: best 6.70 vs bound 3.30 on s0 (relaxation loose; uninformative bound). Uniform-prior ablation running (results/e2/uni_N15_*).

## E3 (hand-off to GripperCubeLiftAligned, honest judge) — first pass
- Honest baseline ALJ (fpjmr quick, TGATE 0.5 true law only + TRUE_STEP=sap, s0-19): 1/11 so far (s8), running.
- **P0 (XFER only, no polish), best of top-4 plans per seed: 5/20 solved (s0, 1, 5, 10, 17), all 5 robust at dt/2.**
  Many other plans lift the cube 7-8 cm but end at 0.03-0.36; 10 of the 15 misses PASS at dt/2 -> timing at dt = 0.05.
  The cheapest (earliest-grasp, step 2-3) plans mostly never grip in MuJoCo (cube dz = 0): servo lag (section 5 row 3).
- Running: P2 (recipe from --from-us), P1 (--warm none) on H100 7460224; XFER lead 0.05 / 0.1 s; D-speed dmax 0.03.

### E3 first pass, final (GripperCubeLiftAligned s0-19, honest judge; dt/2 = finejudge_law FJ_TC=1 HELD_K=0)
| arm | solved | robust at dt/2 | solved seeds |
|---|---|---|---|
| ALJ honest backbone (fpjmr quick) | 3/20 | **0** | 8, 13, 14 (all fragile) |
| P0 XFER only (best of top-4 M1a plans) | 5/20 | 5 | 0 1 5 10 17 |
| P0 with lead 0.05 / 0.1 s | 4 / 3 | 4 / 3 | lead does not help |
| P1 LFDDP only (--from-us --warm none) | 6/20 | 5 | P0's + s14 (fragile); runs stop "exhausted" in ~5 s |
| P2 recipe from the plan (--from-us) | **10/20** | 4 | 0 1 3 5 6 10 11 14 16 17; near: 15 (0.012) 13 12 9 18 (0.016-0.02) |
- vs baseline: P2 3.3x the solves; robust 4-5 vs 0. HP4 (>= 12/20, half robust) NOT yet met: P2's extra solves are fragile
  (the polish trades robustness for the coarse judge; s17 robust under P0, fragile after P2).
- Union rule "P0 if it solves, else P2" = 10/20 with 5 robust.
- Times: R2P front end ~14 s root + 80-150 s rounding per seed (CPU) + P0 rollouts; P2 solved seeds median ~9 s of polish.
- Next: D-margin {0, 0.6} (queued, H100 7459242), D-speed dmax 0.03 (rounding running), M1b tilt (root running, 7460224).

### Relaxation ablation (E7 item, run early): uniform mode prior, same repair / delays / IPOPT guesses
- uniform prior: **0 feasible of 376 candidates on every seed (0/20 seeds with any plan)**; moments prior: 20/20 LIFT-HELD.
  The value is in the relaxation's mode marginals, not in the sampler + repair alone.

### D-speed: dmax 0.03 m per abstract step (was 0.05), M1a N 15
- rounding: 20/20 LIFT-HELD (best cost 7.4-9.5: slower plans).
- **P0 (XFER only): 12/20 solved, 8 robust at dt/2** (s0 1 2 5 6 11 12 13 14 16 17 19), vs 5/20 at dmax 0.05.
  Section 5 signature "pad path lags the plan" confirmed; the fix is the model's speed bound, not an XFER lead.
  **HP4 met by P0 alone** (>= 12/20, >= 2x the honest backbone 3/20, 8/12 robust vs backbone 0/3).
- queued: dmax 0.02; margin {0, 0.6} at dmax 0.03 (H100 7459242); P2 from the d03 controls (H100 7460224).

### E1.3 A-T v1 arm (one free mode; plans cut through the T), body-frame XFER, polish — judge: base law, true goal < 0.01

Pipeline: pop_root_mpc (build 72 s once; per-seed solve med 15 s) -> pop_round.py K 16 (indep sampler; med 27 s, 8
workers) -> xfer_pusht.py --frame body (< 1 s/seed after jit) -> lfddp_v from --from-us. Seed 17: no feasible MFX
plan (all 16 base candidates + no local search) -> zero controls handed over (counted as an R2P seed, not dropped).
Polish runs shared the node with the v2 REL/RND jobs (timings contended, like the base.jsonl baseline).

| arm | solved / 30 | med true goal | med polish s | med total s (root+round+xfer+polish) | misses |
|---|---|---|---|---|---|
| backbone V14 rerun (base.jsonl, contended) | 30 | 0.0019 | 21.9 | 21.9 | - |
| v1 P0 (true-law rollout of XFER us) | 6 | 0.035 | - | ~43 | - |
| v1 P1 (LFDDP only, --warm none --cycle 0, from-us) | 26 | 0.0023 | 1.3 | 47 | 0, 22, 23, 27 (LFDDP exhausted at 0.013-0.08) |
| v1 P2 (V14 recipe --from-us) | **30** | 0.0025 | 18.0 | 67 | - |

P0: pusher tracking rms 2.4 mm, end pose error med 4.4 cm / 0.18 rad (T under-rotates: force-limited lag), even though
the routed timelines overflow 7 s (8.5-17 s; truncated). Gap MFX vs root lb med 22% (v1). v1 P2 polish time per seed
is lower than the backbone's on 17/30 seeds and the two backbone outliers (seed 0 336 s, seed 4 488 s) drop to 91 s and
124 s; but the R2P front end (root 15 s + rounding 27 s) dominates the median total.

### P2 from the dmax 0.03 plans (GripperCubeLiftAligned s0-19, honest judge) — HP4 PASSES
| arm | solved | robust at dt/2 |
|---|---|---|
| ALJ honest backbone | 3/20 | 0 |
| P0 d03 (XFER only) | 12/20 | 8 {2 5 6 12 13 14 17 19} |
| **P2 d03** (recipe --from-us) | **17/20** (misses s3 0.011, s10 0.021, s7 no lift) | **10** {2 4 5 6 12 13 14 15 17 19} |
| P0 d02 (dmax 0.02) | 15/20 | 4 {15 17 18 19} |
- P2 also makes some robust P0 plans fragile (s0, s1, s16 robust or solved under P0, fragile after P2); robust count is
  10 either with P2 alone or with "P0 if it solves, else P2".
- dmax 0.03 is the setting going forward (0.05: transfer lag; 0.02: more solves at dt, fewer robust).

### M1b pinch_tilt (dmax 0.05) rounding, first seeds
- s0-5: 19-51 feasible of ~370; every seed has LIFT-HELD plans; tilt adds ONE-SIDED (pivot) plans the M1a model cannot
  express; best costs equal M1a's (held lifts). ~280-300 s per seed (more candidates fail slowly). Root: 305 s setup,
  ~40 s per seed. M1b at dmax 0.03 queued on 7460224.

## E5 stand-in: GripperCubeLift s40-79 (cube yaw +-0.5) with the planar model in a ROTATED pinch plane
- Not the 3D model M3: the pinch plane is the cube's own y-z plane, wrist yaw commanded to the cube yaw (wrapped to
  the nearest face pair) during the high approach. pop_models.make(..., yaw=True) gives the matching wrist start.
- Check: witness plans through the rotated XFER solve s40-43 4/4, all robust at dt/2 (honest).
- Running: roots (H100 7461922) -> rounding + P0 (CPU) -> P2; paired honest baseline rerun LFJr on the same H100.

### E1.4 A-T v2 (free cells) + Markov sampler, clean baseline, verdict — judge: base law (lfddp_v true goal < 0.01)

- RND for v2: pop_round.py's independent sampler gave 0-1 / 16 feasible base candidates (seeds 0-5; signature
  "samples rarely feasible": consecutive modes must respect the cell graph). `scripts/pop_round_pt.py` wraps
  pop_round.main and replaces only `candidates` (Viterbi + forward-filtering backward-sampling of mode paths that are
  feasible in the cell transition graph, first moments as weights, temps 1 and 2) and filters `neighbors`;
  K 32, 12 local-search rounds. Feasible base candidates med 6.5 / 32; seeds 10 and 17 still 0 / 32 (sequences that
  pass the graph but violate the 0.45 m/s speed bound across a cell vertex -> IPOPT infeasible) -> zero controls
  handed over. MFX vs lb gap med 72% (v1: 22%, but v1's lb/plans are for a model that passes through the T).
- REL v2: build 711 s once (14 modes, bigger cliques), solve med 67 s per seed (shared with rounding workers).
- XFER v2: no routing needed (timeline exactly 7.0 s), pusher rms 1.9 mm, end pose error med 2.2 cm / 0.07 rad.
- P0 numbers below are the judge's (lfddp_v `from-us` event, x64). xfer_pusht.py's own P0 was f32 and disagreed on 2
  knife-edge seeds (v2 seeds 0, 26: 0.034 / 0.14 in f32 vs 1.30 / 2.77 in x64); xfer now runs x64.

Paired table, PushT2dHard s0-29, same node (atl1-1-03-011-3-0, H100). Polish times of clean_V14 / v1c / v2 were
measured with no other job of mine on the node; R2P front-end times (root, rounding) were measured under contention.

| arm | solved / 30 | med true goal | med polish s | front end med s (root + round + xfer) | med total s |
|---|---|---|---|---|---|
| backbone V14, clean rerun (`clean_V14.jsonl`) | **30** | 0.0020 | 10.8 (mean 19.1, max 126) | - | **10.8** |
| backbone V14, contended rerun (`base.jsonl`) | 30 | 0.0019 | 21.9 | - | 21.9 |
| stored V14 (results/vcycle/final.jsonl) | 29 | - | 7.2 | - | 7.2 |
| v1 P0 | 6 | 0.035 | - | 15 + 27 + 0.3 | - |
| v1 P1 (LFDDP only) clean | 26 | 0.0023 | 1.0 | 42 | 46.5 |
| v1 P2 (V14 --from-us) clean | **30** | 0.0025 | **2.4** | 42 | 48.2 |
| v2 P0 | 12 | 0.024 | - | 67 + 44 + 0.1 (+711 build once) | - |
| v2 P1 (LFDDP only) | 26 | 0.0024 | 2.1 | 111 | 117.7 |
| v2 P2 (V14 --from-us) | **30** | 0.0023 | **2.6** | 111 | 122.1 |

v2 P2 vs clean V14 per seed: polish faster on 24/30, lower final goal on 12/30. v1c P2: faster on 26/30, lower on 12/30.
P2 polish worst cases: v2 seed 0 72 s (P0 1.30), seed 10 62 s (zero controls), seed 26 39 s (P0 2.77).
P1 misses: v1 seeds 0, 22, 23, 27; v2 seeds 0, 10 (no plan), 15, 22 — all "LFDDP exhausted" at 0.013-0.26.

**HP3 outcome.** Solved >= backbone - 1: yes (30 vs 30, both P2 arms). Lower median time: NO in total (48 / 122 s vs
10.8 s: the front end costs 4-10x the whole backbone solve), YES for the polish alone (2.4-2.6 s vs 10.8 s; the long
backbone tail 54-126 s disappears except seeds whose plan was bad). Lower median true cost: no (0.0023-0.0025 vs
0.0020; all arms stop at stop_tol 0.003, so the final goal is not a quality signal here). By the stated rule HP3 passes
on the solve count only; the time criterion fails because of REL + RND wall time, not the hand-off.
**E1 outcome rule:** P0 fails on most seeds (6/30, 12/30) but P1 solves 26/30 -> "tracking or law mismatch that polish
repairs". Which: law mismatch, not tracking (pusher error ~2 mm with body-frame tracking): the T under-rotates (v1
0.18 rad, v2 0.07 rad med) — quasi-static abstract law vs MuJoCo's inertia (0.13 s / 0.05 s lags) and the
force-saturated pusher. The hand-off machinery works on this family; nothing from section 5 / F3 was needed beyond
body-frame tracking (F3-iv proximal term not used).

Signatures recorded: (1) v1 model hole (free mode passes through the T) -> plans that need 9-17 s after routing; fixed
by free cells. (2) world-frame XFER pushes air once the T lags -> body-frame tracking. (3) independent sampler on a
model with a transition structure -> 0/16 feasible ("samples rarely feasible", D-samp) -> Markov sampler; still 2/30
seeds without a plan (speed bound at cell vertices). (4) sieve/facial root too slow at N=28 for 30 seeds -> x0-pinned
single build (MPCSolver). (5) f32 vs x64 P0 disagreement on knife-edge seeds.

Files: scripts/pop_models_pusht.py (A-T v1 `push_t_mj`, v2 `push_t_mj2`, witnesses), scripts/pop_root_mpc.py,
scripts/pop_round_pt.py, scripts/xfer_pusht.py, scripts/vplf_e1.sh (copy of vplf.sh writing to results/e1/polish),
scripts/e1_*.sh (drivers), scripts/e1_score.py (this table). Results: results/e1/{root,rnd,xfer_v1} (v1),
{root2,rnd2m,xfer_v2} (v2; rnd2 = indep-sampler record, seeds 6-29 placeholders), polish/*.jsonl + polish/plans.

### E1 (push-T) — summary of the E1 agent's report (details in its sections E1.1-E1.4 above / results/e1)
PushT2dHard s0-29, base law, paired node: clean V14 rerun 30/30 (median 10.8 s); R2P v2 P2 30/30 (polish median 2.6 s,
faster than V14 on 24/30), P1 26/30, P0 12/30 (law mismatch: quasi-static abstract law ignores inertial lags; pusher
tracking 1.9 mm RMS). HP3: solves pass; total time FAILS (front end root 15-67 s + rounding 27-44 s per seed). The
agent needed a Markov sampler over a cell-transition graph and convex free cells for push-T (independent sampling
gave 0-1 feasible of 16) — the same lesson as the pinch repair: mode sequences must respect mode adjacency.

### D-margin (dmax 0.03, P0 only, Aligned s0-19)
| margin | P0 solved | robust |
|---|---|---|
| 0.0 | 10/20 | 4 |
| 0.3 (default) | 12/20 | 8 |
| 0.6 | 11/20 | 4 (partial at time of writing) |

### GripperCubeLift s40-79 (rotated pinch plane, dmax 0.03)
- roots: 128 s setup, ~18 s per seed; rounding 50-75 s per seed; **40/40 LIFT-HELD**.
- P0: 11/40 solved, 2 robust {42, 53}. Per plan 7% solve (Aligned 15%), 32% never grip (Aligned 25%).
- P2 (H100 7459431) and the paired honest backbone rerun LFJr (H100 7461922) running.

### E0-b (push_t N 30, IPM stopped early, then contact_modes rounding)
| IPM its | bound | rounded cost |
|---|---|---|
| 5 / 10 / 15 | -2e4 / -381 / -8.8 | 7.168 / 7.848 / 6.289 |
| 20 | 5.070 | 6.2587 (+0.1%) |
| 30 / converged (35) | 6.0931 / 6.0987 | 6.2522 / 6.2522 |
REL can stop at 20-30 iterations for rounding purposes.

### GripperCubeLift s40-79, P2 and robustness — HP7 FAILS on robustness
| arm (honest judge) | solved | robust at dt/2 |
|---|---|---|
| LFJ stored (fpjmr quick) | 8/40 | 0/8 |
| LFJr paired rerun, same H100 as nothing else | 4/36 at writing (63 66 69 74) | not measured |
| P0 (XFER only), sq_extra 2 / 4 / 6 mm | 11 / 6 / 3 of 40 | 2 / 2 / 2 |
| **P2** (--from-us) | **20/40** | **2** (42, 53) |
- Solves pass HP7's mark (>= 16/40), robustness does not (>= 8 needed).
- Diagnosis (scripts/diag_yaw.py, s43 / s66): wrist yaw reaches the cube yaw by k 10 (servo is fast; not the cause).
  After P2 the jaws sit at 0.0249-0.0250 = the cube half-width: almost no squeeze. dt holds the cube; at dt/2 it slips out
  over 10-20 steps (jaws drift to 0.024, cube back on the table). The polish's own control cost (R on the jaw targets
  around the open reference 0.04) removes the plan's squeeze -> section 5 row "polish moves away from the plan".
- A deeper XFER squeeze makes P0 worse (above), so the remedy is in the polish: F3-iv proximal term to the hand-off
  controls (approved as a fallback). NOT implemented: the stage cost signature (x, w, params) has no time index in
  either the lifted transcription or LFDDP, so a time-varying reference needs a deeper process-local patch.

## Status at end of session 2026-12-01 ~14:00 (all allocations released except 7461922, auto-released after LFJr)
Done: E0-a, E0-b, E1, E2 (M1a; M1b root + 12/20 rounding), E3 (+ D-speed, D-margin, relaxation ablation), E5 stand-in.
Not done: E0-k (kappa; scripts/gpu_q2.sh written, not run), E4 (M2 carry vs push), E5 proper (3D M3), E6, E7 full table, E8.
Next, in order: (1) proximal polish patch (F3-iv) or a squeeze-preserving polish, then rerun P2 on s40-79 for robustness;
(2) cut front-end time (stop REL at 25 its; fewer rounding candidates: 356 -> repair-aware sampler like E1's Markov
sampler); (3) M1b transfer; (4) E4.

## 2026-12-01 afternoon (user: "go ahead with the proximal polish patch and with the transition-restricted sampler")

### Proximal polish (F3-iv) — built and run
Files: `scripts/r2p_tasks.py` (<Task>Clk = task + diag_tasks' passive clock joint, no hold cost; loads u_prox from
PROX_US per seed), `scripts/prox_patch.py` (ProxParams = TranscriptionParams + u_prox; stage cost += PROX_RHO (u - u_prox[k])'
R (u - u_prox[k]), k = round(clock / dt); one patch reaches lifted IP, LFDDP and LPEC), `scripts/plfv_r2p.py` (runs
plfv_dump.py unchanged, applies r2p_tasks + prox_patch just before the driver), `run_dump_r2p.sh`, `fpjmr_r2p.sh`, `pol_prox.sh`
(EXPORT_PATCHED=0, PLAN_MODEL=GripperCubeLiftM03Clk). Unit test `scripts/test_prox.py`: clock variant reproduces the
original rollout to 3e-13 (same metric), clock = k dt, the term is exactly the expected size, seed swap via update().

GripperCubeLift s40-79, honest judge, start AND reference = the P0 controls (R2P0Y):
| arm | solved | robust at dt/2 |
|---|---|---|
| P2 (no prox) | 20/40 | 2 |
| PX10 (rho 10) | 18/40 | (fj running) |
| PX100 (rho 100) | **24/40** | 3 {42, 53, 60} |
- **Correction of the earlier diagnosis.** P2 often returns the hand-off unchanged: the driver's first true-law check already
  meets the goal at dt and stops ("done", 5 its, |u - u0| = 0): 9 of P2Y's 20 solves, 8 of PX100Y's 24, 12 of the Aligned
  P2d03's 17. s43 (the case diagnosed this morning) is one of them, so its fragility comes from the TRANSFERRED plan, not
  from the polish removing the squeeze. The jaw targets there are 5 mm inside the cube face (about 2 N per pad); at dt/2 the
  cube rotates about the vertical (yaw 0.12 -> 0.49) and drops. The proximal term cannot act on those seeds; where the
  polish runs, rho 100 adds solves (+4) but not robustness.

### Transition-restricted (Markov) sampler — `pop_round.py --sampler markov` (default K, --switch-eps 0.1, --top)
Per contact point: mode-adjacency graph (LP on the knot sets, as the repair), start set from the point's position at x0
(meta['pad_points']), Viterbi + FFBS under the relaxation's marginals, HMM switching prior eps = 0.1 (sampler only; no
cost term); groups sampled independently, tempering 1 / 2 gives switching-time variety (no delay grid).

M1a dmax 0.03, Aligned s0-19:
| rounding | cands/seed | feasible | LIFT-HELD seeds | median s/seed | median best cost | P0 seeds solved (robust) |
|---|---|---|---|---|---|---|
| repair + per-pad delays (top 4) | 356 | 6.7% | 20/20 | 65 | 10.57 | 12 (8) |
| markov K 16 (top 4) | 16 | 51% | 20/20 | 17 | 9.50 | 7 (3) — per plan 13/80 vs 12/80: same transfer rate |
| markov, UNIFORM prior | 16 | 34% | **0/20** | | | |
| **markov K 32, top 8** | 32 | 47% | 20/20 | 28 | | **18/20 (12 robust)**, 56/160 plans solve |
- HP2 (plan within 60 s/seed) now passes. The relaxation ablation still decides: with the graph alone, no lifts.
- Markov K 32 + top-8 P0 (no polish) beats every polished arm on Aligned (P2d03 17/20, 10 robust; backbone 3/20, 0).

### Markov K 32 / top 8 on GripperCubeLift s40-79 (rotated pinch plane, dmax 0.03) and the proximal polish on top
| task | arm | solved | robust at dt/2 |
|---|---|---|---|
| Aligned s0-19 | backbone ALJ | 3/20 | 0 |
| Aligned s0-19 | markov K32 top-8, P0 (no polish) | 18/20 | 12 |
| Aligned s0-19 | **+ proximal polish rho 100 (PXMA)** | **19/20** | **13** |
| CubeLift s40-79 | backbone LFJ stored / paired rerun | 8/40 / 4/40 | 0 / – |
| CubeLift s40-79 | markov K32 top-8, P0 (no polish) | 27/40 | 10 |
| CubeLift s40-79 | **+ proximal polish rho 100 (PXMY)** | **36/40** | **9** |
- **HP7 passes with the planar stand-in** (>= 16/40 and >= 8 robust; backbone 8/40 with 0 robust). Not yet the 3D model (E5).
- The polish adds solves (27 -> 36; 23 of the 36 are unchanged hand-offs) but not robustness (10 -> 9): the remaining
  fragility is in the transferred grasps themselves (cube rotates about the vertical in the grasp at dt/2).
- Resources released 2026-12-01 ~16:30.

## 2026-12-01 evening (user: "go ahead with E5 and why yawed grasps spin out at dt/2; if fruitful scale to Allegro; check old problems")

### Spin-out diagnosis: single-sphere grasps (model error, fixed in the model)
- M1a treats a pad as ONE point (its lowest sphere); the real pad has two spheres 20 mm apart vertically. Plans grip with the
  low sphere 15-25 mm ABOVE the cube centre (the wrist-height cost pulls the grip up; the face bound allowed it), so the
  upper sphere is above the cube top: one contact per pad, free to turn about the line through the two contacts.
  Fragile plans grip highest (median 23 mm, at the top edge) vs robust ones ~20 mm (MKY32P0, MK32P0, R2P0d03 alike).
- Fix (F3-iii "model both pad spheres", section 2.2 rule 2): `pad_dz=0.02` — on a side-face contact both pad spheres lie
  on the face (vertical bound r_z <= h - 0.02). Same knot-set change in the adjacency. Witness still feasible.
| task | arm (markov K32, top-8, P0 = no polish) | solved | robust at dt/2 | plans solving |
|---|---|---|---|---|
| Aligned s0-19 | single sphere (before) | 18/20 | 12 | 56/160 |
| Aligned s0-19 | **two spheres** | **20/20** | **20** | 115/160 |
| CubeLift s40-79 | single sphere (before) | 27/40 | 10 | 53/320 |
| CubeLift s40-79 | **two spheres** | **40/40** | **27** | 213/320 |
(backbone, honest: 3/20 with 0 robust; 4/40 paired, 8/40 stored with 0 robust.) Rounding 26-49 s/seed, root ~15 s/seed.

### E5 (3D model M3 `grip3d`) — HP6 FAILS on an H100
- Model: cube frame (cube yaw 0, translating cube), pad x-y each + wrist height (8 states; jaw axis = pL - pR, no yaw
  variable, |pL - pR| inside the stroke), 9 modes per pad (4 side-face contacts with both pad spheres on the face, 5 free
  cells), 3D pyramidal cones, quasi-static force AND torque balance with table torque bounded by tau_k * N (so a lifted cube
  must be held against spinning by the pads alone). Witness feasible (1e-17) on s40-42; adjacency correct.
- Size: merged-cover cliques up to 22 variables (M1b 17, M1a 15). N = 12: setup 1466 s (build 1077), then OOM
  (69 GiB allocation) in the first solve; N = 8: setup 676 s, OOM (57 GiB). Retrying N = 8 on an H200 (141 GB).
- Reading: the 3D model is not needed for the cube lift (the rotated planar model gives 40/40 with two-sphere pads); F2's
  "two-level" option (planar model in a chosen pinch plane) is what is in use. The 3D model's size must come down
  (per-pad cliques, fewer cells, no table-torque inputs) before stack / placement.

### E6 (Allegro bar, AllegroBBarLift20H, dt 0.02, honest judge) — planar pinch model M4p `pinch_allegro`
- Reach regions (scripts/allegro_reach.py; handik IK on a wrist-frame grid in the pinch plane, finger group ff/mf/rf at the
  same (x, z) with spread 0.04 along the bar, thumb separate): finger box x [-0.025, 0.075] z [-0.095, -0.045]; thumb box
  x [-0.070, -0.015] z [-0.095, -0.035] (wrist frame). Tip capsules r 12 mm.
- M4p = M1a with the finger group and thumb as the two pads (own heights), reach boxes instead of a jaw stroke, the bar
  cross-section (r 15 mm + tip radius) with side contact only within +-8 mm of mid-height. Witness feasible (0 viol).
- REL: 206 s setup, ~35 s/seed. RND (markov K32 top-8): 20/20 LIFT-HELD, 37% feasible, 30 s/seed.
- XFER (scripts/xfer_allegro.py): wrist yaw / along-bar offset while high, then the planar path; finger joints by IK per
  knot (error 1e-5), squeeze 12 mm inward on contact steps. dt/2 = fine_alg (DT / 2, contact tc floored at 2 x base dt).
- Witness through XFER: bar rises 6.5 / 8 cm (metric 0.025); + final-position ILC (3 passes): s0, s1 solved at dt
  (0.0005); dt/2 0.0108 / 0.0091 (s1 robust).
- R2P plans, plain P0 and final-position ILC: 0/20 (no plan lifts the bar > 5 cm). Cause (diag_alg.py, s0): the plans grip
  by step 4 with the tips at the edge of the reach box; the wrist lags and sags (lowest 0.135 m vs planned 0.111 m) and
  rises before the fingers close: tips never touch. Section 5 signature "pad path lags the plan".
- XFER tracking ILC (3 passes on the wrist always and the fingers on free steps; plan section 2.6 XFER-ilc): s0 lifts
  6.8 cm (metric 0.0155), wrist error <= 5 mm. Full run (track 3 + final-position ILC 2, top 4) running on 20 seeds.
- **Allegro bar, R2P with XFER tracking-ILC (3) + final-position ILC (<= 2), top 4 plans, no polish: 20/20 solved, 20/20
  robust at dt/2** (honest judge; final metric ~1e-4, held-5 metric <= 3e-4, bar 8.0 cm up at rest, peak 8.2 cm; dt/2
  final ~0.003). 64/80 plans solve. ILC refines open-loop controls on up to ~12 true-law rollouts per plan (the polish also
  optimizes against the true law); dt/2 is an independent check.
- Baseline under the SAME evaluator (scripts/robust_alg.py: final metric at dt, and at dt/2 with tc floored): stored BBJ
  plans (judge-only gate + TRUE_STEP) replay 7/20 solved, 2 robust (s7, s12). The driver's own criterion (held + robot at
  rest) gave 3/20. Previous session (base law): best rest-robust 6/20.
- Next: harder Allegro grasps. AllegroScrewdriverLift20H (handle capsule r 1.3 cm on two support spheres, axis 2 cm up, 50 g;
  same yaw convention as the bar) with M4p obj='sdriver'; honest baseline SDJ (tool_fast.sh FEFF=1, quick) running.

## Old problems (HP8) — 2026-12-01 15:10-16:05, H100 7464917 (atl1-1-03-010-30-0) + 7464920 (atl1-1-03-011-13-0)

Judge everywhere in this section: BASE law (no TGATE / TRUE_STEP), lfddp_v true goal < 0.01 (user decision for old tasks).
Results in results/hp8/ (gate/, root_*, rnd_*, xfer_*, polish/, logs/); tables from `scripts/hp8_score.py`.

### (A) Gate GN2 through the R2P wrapper — HP8 gate part PASSES
- How the gate runs: `handoff_2026-11-25_mech/scripts/gateN.sh <label>` = V14 flags + `--ip-guard-tau 0.3 --handoff-from autosim`,
  LFV=next (lfddp_v_bench_next.py), HFA=auto, SCRIPT=handoff_2026-11-23_bench/scripts/plfv.py; 112 seeds (vgateA set) +
  AllegroPen 0:1 twice (p1, p2) + AllegroCube 0:2. The gate driver is NOT plfv_dump.py, but plfv_dump.py has the same LFV=next
  branch (same lfddp_v_bench_next.py), so the gate can be run through plfv_r2p.py without forcing anything.
- Rerun: `scripts/gate_hp8.sh HP8G` (copy of gateN.sh with SCRIPT=scripts/plfv_r2p.py, PROX_RHO / TGATE / TRUE_STEP unset;
  `scripts/vplf_hp8.sh` = vplfA.sh writing rows to results/hp8/gate/gate.jsonl, plans to node /tmp). Node 7464917, nothing else running.

| task | seeds | stored GN2 (base law) | stored GN2LJ (honest) | HP8G rerun via plfv_r2p.py (base law) | time stored / rerun s |
|---|---|---|---|---|---|
| FingersSphere2dRandomizedHardLong | 0-23 | 24 | 22 | 24 | 681 / 514 |
| FingersSphere2dRandomized | 0-23 | 24 | 24 | 24 | 414 / 301 |
| PushSphere2d | 0-9 | 10 | 10 | 10 | 206 / 134 |
| PushSphere2dHard | 0-9 | 10 | 10 | 10 | 65 / 68 |
| AllegroBallTableHard | 0-9 | 10 | 10 | 10 | 438 / 332 |
| PushMultiSphere2d | 0-5 | 6 | 6 | 6 | 149 / 114 |
| PushBox2d | 0-5 | 6 | 6 | 6 | 273 / 231 |
| PushSquareKnobTable | 0-19 | 20 | 20 | 20 | 313 / 287 |
| AllegroPen p1 / p2 | 0 | 1 / 1 | 0 / 0 | 1 / 1 | 700 / 437 |
| AllegroCube | 0-1 | 2 | 2 | 2 | 551 / 366 |
| **total** | 114 | **114** | 110 | **114/114** | 3791 / 2783 (wall 39 min) |
- No seed changed status. 73/114 rows reproduce the stored true goal to 1e-6 relative, 84/114 the same iteration counts (GPU
  nondeterminism elsewhere). Per-seed time ratio median 0.91. Closest call: PushBox2d s3 0.00985 (stored 0.00122).
- r2p code touches nothing here: r2p_tasks only registers new *Clk task classes, prox_patch is applied only for PROX_RHO > 0.

### (B) R2P on PushT2d and PushBox2d (abstract models: `scripts/pop_models_hp8.py`)
Models (E1's A-T v2 construction, parameterized by geometry; registered in-process by `hp8_root.py` / `hp8_round.py`, pop_models.py untouched):
- `push_t5_mj2`: PushT2d = T geometry of E1, yaw seed range +-1.0, H 100 (5 s) -> N 20, dt 0.25; Q 5 (x^2+y^2) + 0.5 yaw^2.
- `push_box_mj2`: PushBox2d (examples/tasks/push_box_2d.py): box half sizes 0.15 x 0.08 inflated by r 0.03, joint = box centre,
  damping 20 / 0.4, servo kv 10 boxed to 0.45, pusher start (-0.1, -0.15), H 80 (4 s) -> N 16; Q 5 (x^2+y^2) + 0.1 yaw^2;
  4 faces + 4 free cells (8 modes). Both carry meta knot_sets / pad_points (generic markov sampler). Witnesses feasible on
  seeds -1, 0-19 (viol <= 1.1e-16).
- Pipeline: `hp8_front.sh` (REL hp8_root.py one x0-pinned build; RND+MFX K 32, 12 local-search rounds), `hp8_tail.sh`
  (XFER `xfer_hp8.py` = xfer_pusht.py generalized: geometry by task, H = task.horizon; top 4 plans, body frame, f64;
  polish `hp8_polish.sh` / `vplf_hp8p.sh` = vplf_e1.sh: P2 = V14 --from-us, P1 = LFDDP only, BASE = V14 from scratch).
- Samplers: push-T with E1's cell-graph sampler (HP8_PT=1, pop_round_pt). NOTE: because push_t5_mj2 has knot_sets, pop_round's
  repair + delays (0-4) also ran on those candidates (median 140 candidates per seed instead of E1's 32). Box: generic
  `--sampler markov` (default switch eps 0.1), plus variants from the same moments: eps 1.0 (Be1) and K 128 eps 0.1 (Bk128).
- Polish arms and paired backbone on node 7464920 with nothing else of mine running (B, T); Be1 polish on node 7464917
  (also idle by then). Polish times exclude nothing: the first seed of each process carries the jit (backbone s0 183-190 s).

| task | seeds | stored backbone | V14 rerun (paired) | R2P P0 | R2P P1 | R2P P2 | med polish s: V14 / P2 | front end med s (root + round + xfer) |
|---|---|---|---|---|---|---|---|---|
| PushT2d | 0-17 | 18/18 (V14, final.jsonl, med 3.0 s) | 18/18 | 7/18 | 15/18 (miss 13 15 16) | **18/18** | 3.2 / 1.3 | 47 + 21 + 0.1 (+765 build once) |
| PushBox2d (eps 0.1) | 0-19 | 6/6 on s0-5 (GN2, med 6.3 s) | 20/20 | 7/20 | 20/20 | **20/20** | 1.8 / 0.3 | 13.5 + 9.7 + 0.1 (+427 build once) |
| PushBox2d (eps 1.0, Be1) | 0-19 | | | 8/20 | 20/20 | **20/20** | – / 1.3 | 13.5 + 7.9 + 0.1 |
| PushBox2d (K 128, Bk128) | 0-19 | | | 10/20 | – | – | | 13.5 + ~10 |
- P2 vs paired V14 per seed: PushT2d polish faster on 14/18, lower goal on 10/18; PushBox2d faster on 18/20, lower goal on 8/20.
- HP3-style verdict on the old 2D tasks: solves = backbone (18/18, 20/20); polish faster; total time loses (front end 22-70 s
  per seed + one-time builds 7-13 min vs a 2-3 s backbone solve). Final goal is not a quality signal (all stop at stop_tol).
- P0 misses, by signature:
  - PushT2d: 14/18 plans reach the goal IN THE MODEL (plan goal < 0.01) but P0 solves 7: law mismatch as in E1 (pusher tracking
    1.8 mm rms; T ends 1.8 cm / 0.05 rad off; quasi-static law vs inertial lags). P1 misses 13, 15, 16 are the seeds whose plan
    itself stops short (plan goal 0.015 / 0.065 / 0.057).
  - PushBox2d eps 0.1: only 7/20 plans reach the goal in the model; the rest push on ONE face and stop (e.g. s2 plan goal 0.15,
    modes "7744000000000000": free in the left then top cell, then push the top face to the end, no second face). Transfer is fine (P0 tracks the plan: end error 2.5 cm,
    0.03 rad). The rounding is sampler-limited: with eps 1.0 (no switching prior) 12/20 plans reach the goal and the best costs
    drop (s2 2.67 -> 0.59, s8 5.54 -> 2.07, s11 1.29 -> 0.67); K 128 at eps 0.1 also helps (10/17 seen). The markov sampler's
    switching prior eps 0.1 (chosen on the pinch) is too sticky for pushing, where face switches are the plan.
- MFX gap to the root bound: PushT2d med 48%, PushBox2d med 129% (eps 0.1).

### Other gate families: can R2P address them now?
| family (gate seeds) | R2P abstract model | status |
|---|---|---|
| PushBox2d (6) | A-B built here (push_box_mj2) | works: 20/20 P2 |
| PushT2d / PushT2dHard (not in the gate) | A-T v2 (E1) / push_t5_mj2 | works: 18/18, 30/30 P2 |
| PushSphere2d / Hard (10 + 10) | straightforward: disk object (sphere inflated by r), contact / free modes with a degree-2 circle row (normal along p - s, frictionless condim 1), no rotation, damping 5 viscous law, kv 100 servo. Free region is non-convex (outside a disk) -> no linear knot sets; use contact / free with the circle inequality and the indep or a 2-mode markov sampler | not built (cheap, ~1 h) |
| PushMultiSphere2d (6) | as PushSphere2d + a distractor disk with object-object complementarity (gap x normal force = 0) and its own viscous law | not built (moderate) |
| PushSquareKnobTable (20) | square knob on a fixed hinge, friction (condim 3: stick / slide modes per face), angle up to +-2 pi with unwrapped yaw, H 400 (8 s) -> large N or coarse dt | possible but not straightforward (friction modes, long horizon) |
| FingersSphere2dRandomized / HardLong (24 + 24) | needs ABS rule 5 robot kinematics: two 2-link capsule fingers (joint-angle FK in the model, capsule-segment vs sphere contact, friction 0.2) | not straightforward (needs a finger reach/kinematics model) |
| AllegroBallTableHard (10), AllegroCube (2), AllegroPen (2) | 3D hand, SO(3) object (M3/M4-level models; E5/E6 not done) | cannot address now |
So R2P can currently address the push-polygon family (PushT2d, PushT2dHard, PushBox2d), the sphere pushes with a small model
each, and none of the finger / Allegro gate tasks. The gate itself is unaffected (front end opt-in), so HP8 holds.
- 2026-12-01 ~16:40: scratch file quota full (996k/1M). SDJ (screwdriver honest baseline) died writing its first plan (Errno 122); SDP0T rows were saved. Deleted my regenerable per-plan control files (results/e3/us, results/e6/us *p[0-7]_*; 2.5k files; best-per-seed files kept). Screwdriver first pass: rounding LIFT-HELD 17/20; P0 track+ILC 1/20 (s19, robust), 1/80 plans lift — not diagnosed. All my allocations released.

### Screwdriver lift (AllegroScrewdriverLift20H), first pass and diagnosis (2026-12-01 evening, after the quota cleanup)
- First pass (M4p obj='sdriver', same support law as the bar): rounding LIFT-HELD 17/20 (s0, ... NONE); P0 track+ILC 1/20.
  On the LIFT-HELD seeds the tool never rises and ends far away (final metric 65-90).
- Diagnosis (scripts/diag_alg.py, diag_roll.py; s1): the thumb touches first (k ~65) with the finger group ~2 cm away; the
  screwdriver ROLLS 28 mm sideways and turns 81 deg with no height change — pure rolling on its 2 cm support spheres, which
  sit on the tool axis (28 mm / 20 mm = 1.4 rad). The abstract model had table friction and no sliding while supported, so a
  one-sided thumb push was legal in the plan. Section 5: law mismatch (D-sl).
- Fix (model): ALG_OBJ support='roll' for the screwdriver: no sideways support force (mu_table 0) and no no-slide row, plus
  torque balance about the tool axis (pads only). A one-sided push is now infeasible; plans must close both sides together.
  Witness still feasible; the bar is unchanged (support='slide').
- Running: SDJ honest baseline (tool_fast FEFF=1 quick, s0-19), and R2P v2 (sd2 roots -> sdr2 markov K32 -> SDP0T2 P0
  track 3 + ILC 2, top 4). xfer_allegro now saves only the best controls per seed (file quota).
- Rolling support (sd2): rounding LIFT-HELD 20/20 (83% of candidates feasible); P0 track+ILC **11/20 solved, all 11 robust**
  (s2 4 5 7 8 9 11 15 16 17 19); 22/80 plans solve. All 58 failing plans have the finger group entering contact ~1.5
  steps before the thumb with zero planned force; all 22 solving plans close both sides on the same step with force.
- XFER rule changes tried on the same plans: squeeze only with planned force (SDP0T3), and hover 3 mm off the surface on
  zero-force contact steps (SDP0T4): both still 11/20. Bar re-checked under both rules: 20/20, 20 robust (no regression).
- Trace (s0, SDP0T4): at k80 the finger group presses (-5.6 mm) while the thumb is still 31 mm away; the plan lets the thumb
  close 3 cm in one 0.18 s step (dmax was tuned on the gripper); the kp-3 finger servos lag; the tool rolls at k85.
- Fix (model, D-speed per actuator group): `dtip` bounds fingertip motion relative to the wrist per step (0.01 m), N = 18.
  Witness updated and feasible. Running sd5 (roots -> markov -> P0 track + ILC). SDJ baseline: 4 seeds done so far.
- sd5 (rolling + dtip 0.01, N 18): rounding LIFT-HELD 20/20; P0 9/20, 3 robust -> WORSE than sd2; dtip dropped.
  Pooling sd2 + sd5 plans per seed (selection by the dt judge): 14 solved, 8 robust (selection picks fragile plans).
- **Screwdriver result (honest judge, s0-19): R2P sd2 (rolling support, P0 track + ILC) 11/20 solved, all 11 robust at dt/2;
  backbone SDJ (tool_fast FEFF=1 quick) 1/20 (s11), 0 robust (robust_alg.py, same evaluator).** Earlier session (base law)
  4/10 with no honest robustness.
- Remaining screwdriver failures: one side (the finger group) reaches the handle first in MuJoCo and the tool rolls away;
  XFER squeeze / hover rules did not change outcomes; not yet solved (candidate: closing ILC on the contact-arrival time).
- Resources released ~19:00.

### Contact-arrival correction (XFER, user request 2026-12-01 night) — screwdriver 20/20 robust
- scripts/xfer_allegro.py --arrival P: after 3 tracking-ILC passes, roll out, find the first step each side (finger group
  tips / thumb tip) is within 0.5 mm of the tool (mj_geomDistance on the rollout states; native contact lists miss these
  pairs), and ADVANCE the late side's finger-joint targets by the gap (keeps the planned lift timing). If only one side
  arrives (the tool rolls away first), the gap is the planned contact time minus that arrival (>= 5 steps). <= P passes,
  then the final-position ILC as before.
- Delaying the EARLY side instead (first version) synchronized arrivals (s0: 82 / 81) but the grasp then came after the
  planned lift: no lift. Advancing the late side: s0, s1 (both previously failing) solved and robust.
- **AllegroScrewdriverLift20H s0-19 (rolling-support plans sdr2, top 4, --arrival 4 --ilc 2): 20/20 solved, 20/20 robust at
  dt/2, 72/80 plans** (was 11/20 without the arrival correction; backbone SDJ 1/20, 0 robust). Thumb advanced 0.3-0.9 s.
- Bar re-check with the same flags running (BARARR).

### Batched IP-PAS rounding (scripts/pop_round_ippas.py) — built, debugging notes
- One vmapped jitted IP-PAS call (mujodico.trajopt fatrop_ref IpPasSolver, axis_name 'many', VMAP_AXIS) for all candidates
  of all seeds. Formulation: clock state (stage index), x_{k+1} lifted into w (explicit dynamics), modes as a per-problem
  table, row-activity masks per mode combination (inactive equality -> slack = 0, inactive inequality -> 1 >= 0).
- Two rank problems had to be removed (IP-PAS regularizes only the Hessian block, like FATROP; equality rows must have
  full row rank in w per stage): (1) rows on the fixed x_0 at stage 0 (checked as data, then dropped); (2) rows that depend
  only on a stage's start state (e.g. "on the face at the start" after a free step): moved one stage back and evaluated on
  x_{k+1} (in w), with repeats of the previous stage's end-state rows dropped (detected numerically per mode pair).
  Before: every problem `step_error` at iteration 0. After: the test candidate converges (status success, 90 its, 9
  restoration phases), viol 1e-17, cost 117.33585 = IPOPT's 117.33585.
- CPU timing (smoke, before the fixes): compile 265-370 s, steady 0.76 s / 4 problems, 2.86 s / 8 problems. Full Aligned
  comparison (20 seeds x 32, CPU, GPUs blocked by the GPU-minutes cap) running.
- Bar re-check with --arrival 4 --ilc 2 (BARARR): 20/20 solved, 20/20 robust, 73/80 plans (was 64/80): no regression.
- 2026-12-01 20:25 probe (H100, 2 seeds x 16 candidates, one 32-problem vmapped batch, max_iter 100): compile + solve 1064 s,
  steady solve 458 s (~4.6 s per batched iteration); status: 1 success, 1 max_iter, 3 restoration_failed, 27 step_error;
  2/32 feasible. IPOPT: ~2 s/candidate on CPU, ~50% feasible. The single-candidate rank fixes do not cover most mode
  sequences (other rank-deficient row sets), and the vmapped solve is very slow per iteration (likely all-branch
  execution under vmap when problems disagree, incl. restoration). Full runs (20 seeds x 32, CPU and GPU) stopped after
  1.5-2 h without output. IPOPT rounding stays the reference; batched IP-PAS not usable yet.

### Batched ALPAS rounding (scripts/pop_round_alpas.py; user suggestion 2026-12-01 night) — 8x faster rounding
- tap_sos_jax.alpas_fast.AlpasFast (augmented-Lagrangian primal-dual Newton, associative-scan Riccati, one flat while
  loop): implicit (x, u, x_{t+1}) rows as written; stage class c_t = t with the fixed modes in a per-problem table (no
  lax.switch); zero / repeated rows absorbed by the AL (no rank requirement); lockstep-free chunks (K = 50 its per call on
  the still-active problems, padded to a power of 2; bench_alpas_ms.chunked pattern).
- Needed: primal regularization (reg 1e-6; reg 0 -> NaN, a singular Hessian block) and the exact Lagrangian Hessian (GN
  stalls at viol 0.018; exact: 39 its, cost 117.33585 = IPOPT, viol 6e-16).
- Aligned two-sphere, s0-19, 32 markov candidates each (640 problems), H100: 61 s total incl ~25 s compile (3 s/seed vs
  IPOPT 49 s/seed); 223/640 feasible (35%, IPOPT 35%); LIFT-HELD 20/20; best cost = IPOPT on 18 seeds, lower on 2.
- But transfer (P0, top 8, honest): ALPAS-only plans 19/20 solved, 8 robust (37/132 plans). Cause: the quasi-static model
  leaves the squeeze free; the AL solution sits on the friction-cone limit (|ft|/fn 0.92 = mu/(1+m), fn 0.53 N) while
  IPOPT's interior-point solution is central (0.17, 2.85 N); XFER turns planned force into squeeze depth.
  + one local-search round (batched): 20/20, 15 robust; three rounds: 12 robust.
- **Hybrid: batched ALPAS screening + 1 batched local-search round + IPOPT re-solve of each seed's top 8 from the ALPAS
  solution (CPU pool): 20/20 solved, 19 robust (102/160 plans), fn 2.85 N; 123 s for 20 seeds = 6.2 s/seed (IPOPT-only
  49 s/seed).** Breakdown: candidates + compile 3.8 + 55.7 s, local search 27 s, IPOPT top-8 35 s.
- Batched IP-PAS (pop_round_ippas.py) abandoned for now: 27/32 step errors and ~4.6 s per batched iteration.

### Hybrid rounding (batched ALPAS + local search + IPOPT top-8 re-solve) on the other tasks (2026-12-01 night)
| task (honest judge) | rounding | s/seed | seeds solved | robust at dt/2 | plans solving |
|---|---|---|---|---|---|
| GripperCubeLiftAligned s0-19 | IPOPT | 49 | 20 | 20 | 115/160 |
| | hybrid (600 its, 1 LS round) | 6.2 | 20 | 19 | 102/160 |
| GripperCubeLift s40-79 (yaw) | IPOPT | 26 | 40 | 27 | 213/320 |
| | hybrid (600 its, 1 LS round) | 4.2 | 40 | 26 | 178/320 |
| Allegro bar (arrival 4 + ILC 2, top 4) | IPOPT | 30 | 20 | 20 | 73/80 |
| | hybrid (600 its, 1 LS round) | 6.9 | 20 | 20 | 71/80 |
| Allegro screwdriver (arrival 4 + ILC 2, top 4) | IPOPT | 44 | 20 | 20 | 72/80 |
| | hybrid (600 its, 1 LS round) | 6.0 | 14 | 14 | 35/80 |
| | **hybrid (2000 its, 3 LS rounds)** | 8.1 | 19 | 19 | 59/80 |
- Screwdriver gap (first hybrid): ALPAS does not converge on ~90 of the shared base candidates that IPOPT solves (ALPAS-only:
  9); on 8 seeds the best base plan changes, the local search starts elsewhere, and the top plans grip late (step 13-14 of
  15, 4-7 zero-force contact steps). 2000 its did not recover those candidates (still 90), but 3 LS rounds did most of the
  rest. Remaining option: IPOPT fallback for ALPAS-unconverged base candidates (~4-5 per seed).
- Recommended settings: --max-iters 2000 --rounds 3 --ipopt-top 1 (pop_round_alpas.py).
