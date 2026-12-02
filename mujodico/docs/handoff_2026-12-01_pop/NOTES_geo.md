# NOTES_geo: geometry that scales — run log (HANDOFF_geometry_scaling.md)

Started 2026-12-01 15:40. Compute: H100 7465430 (atl1-1-03-010-30-0, 3 h, shared node with the POP thread's r2p_o1),
CPU slices 7465437 (atl1-1-03-003-16-1, 8 cores) and 7465438 (atl1-1-03-004-5-2, 8 cores). A 24-core CPU node and an
8 h GPU were not grantable (fragmented CPU partition; GPU-minutes cap).

Reference configuration: the POP thread's current best M1a = two pad spheres (`pad_dz 0.02`) + `dmax 0.03`, Markov
sampler K 32 / top 8, P0 = `xfer_grip.py` (no polish). Its own numbers (NOTES.md, two-sphere table): Aligned s0-19
20/20 (20 robust), CubeLift s40-79 40/40 (27 robust), honest judge. These replace the single-sphere references
(18/20 (12), 27/40 (10)) quoted in the handoff.
Judge everywhere below: honest (TGATE 0.5 true-law only + TRUE_STEP=sap), dt/2 robustness on the best plan per seed.

Code (all new, in `scripts/geo/`; no edit of pop_models.py / pop_round.py / NOTES.md / packages):
- `wrench_lp.py`: B1 plain LP, B3 mode-fixed LP (`mode_fixed_lp`), SA-1 conditional-balance LP (`wrench_lp_sa1`),
  planar-pinch adapter writing `_round.npz` in the pop_mroot format.
- `pop_gen.py`: generated planar pinch model from a patch list (A1), `free='merged'` (A2), `subdiv=n`; registers
  `gen_pinch` into pop_models.MODELS on import. `mroot_geo.py` / `round_geo.py` wrap pop_mroot / pop_round with the
  registration and a parent-aware LIFT-HELD classifier. `merge_prior.py`: merged prior -> 6-mode cell prior.
- `patches.py`: patch list from the MuJoCo model (box / sphere / capsule / cylinder / mesh), slot inflation and extent,
  accessibility (analytic SDF of the other geoms), adjacency, planar section, M1a check.
- `cover_sizes.py`, `prior_swap.sh` (E1 driver), `geo_score.py` (tables).

## E2 checks (done first because E0-c needs the generator)
- **HA1 rows: PASS.** `gen_pinch` with M1a's faces and free cells equals `pinch_lift` row by row (stage_eq,
  stage_ineq, cost, knot sets, x0) on 50 random points: max error 0.0, for {}, {dmax 0.03, pad_dz 0.02} and the yaw
  seed map. (The bound / LIFT-HELD half of HA1 is implied: identical rows in identical order give the identical POP.)
- **Patch generator vs M1a: PASS.** `patches.py` on GripperCubeLiftAligned body cubeA, slot r = 6 mm, extent
  e = (0, 0, 0.02): 6 faces, bottom face flagged inaccessible at rest, planar section {+y, -y, +z} equals M1a's
  normals, offsets Hc and tangent bounds (incl. pad_dz) to 0.0. Capsule: 48 patches (cap reached), 5 bottom patches
  inaccessible; tall box: 6 faces.
- Note: the hand-written M1a witness is infeasible at dmax 0.03 (violation 0.78 on M1a itself: written for 0.05).

## E0-b cover probe (M1a two-sphere, Aligned s0-19, H100 7465430)

Clique sizes (`cover_sizes.py`, no build):
| model | cover | cliques | largest clique | largest block (rows) |
|---|---|---|---|---|
| M1a (nu 16) | auto | 90 | 15 | 136 |
| M1a | raw | 120 | 15 | 136 |
| M1a | supp | 690 | 6 | 28 |
| M1a merged free (A2, nu 12) | auto | 90 | 13 | 105 |
| M1a merged free | supp | 510 | 5 | 21 |
| M1a faces x2 (nu 22) | auto / supp | | 18 / 9 | 190 / 55 |
| M1a faces x2, merged (nu 18) | auto / supp | | 16 / 7 | 153 / 36 |
| grip3d N 8 (nu 27) | auto / supp | 56 / 656 | 22 / 11 | 276 / 78 |

Roots (x0-pinned MPCSolver, 80 its max, every solve ends 'nonfinite' as before):
| root | setup s | solve s/seed (med) | its | lb (med) |
|---|---|---|---|---|
| auto (POP thread's ts_A, other node) | 140 | 15.3 | 43 | 4.03 |
| raw | 106 | 12.9 | 43 | 3.67 |
| supp | 71 | **2.5** | 57 | 3.31 |
| merged free mode (E0-c, auto) | 71 | 6.9 | 45 | 6.33 |

grip3d (concurrent session's logs, `logs/g3_probe.log`, `logs/g3_N8.log`): auto cover N 12: setup 1466 s (build 1077 s),
first IPM step OOM (69 GB requested on the H100, 45 GB host RSS); N 8: setup 676 s, OOM at 57 GB. The monolithic 3D
model does not run on one H100. supp-cover probe queued (E3 GPU queue).

grip3d supp cover (this session, H100 7465430, N 8, seeds 40-41): setup **139 s** (build 24, jit 65), solve 5.0-7.4 s/seed
(49-52 its, 'nonfinite' as all roots), **peak GPU 1.3 GB**, host RSS 4.6 GB — against OOM at 57-69 GB with the auto cover.
The split (constraint-support) cover makes the 3D POP fit; whether its marginals still round to grasps is E8.1 below.

## E1 prior swap (Aligned s0-19, two-sphere M1a, markov K 32 / top 8, P0 = xfer_grip, honest judge)
All arms on the CPU slices of this session; prior files `results/geo/<arm>_s<seed>_round.npz`; table by
`geo_score.py e1`. Rounding times are with 2 seeds x 4 workers on an 8-core slice.

| arm (prior) | LIFT-HELD seeds | Markov feasible | P0 solved | robust dt/2 | plans solving | prior s/seed |
|---|---|---|---|---|---|---|
| uniform (rerun) | 0/20 | 30% | 0/20 | 0 | 0/160 | 0 |
| plain wrench LP, gamma 0.1 (Euclidean reach) | 10/20 | 54% | 10/20 | 10 | 14/160 | 0.004 |
| SA-1 conditional-balance LP, gamma 0.1 (Euclidean reach) | 20/20 | 96% of 10 | 8/20 | 8 | 33/160 | 0.035 |
| moments, raw cover (E0-b) | 20/20 | 37% | 20/20 | 18 | 95/160 | 12.9 (GPU) |
| moments, auto cover (reference rerun) | 20/20 | 35% | **20/20** | **20** | 115/160 | 15.3 (GPU) |

- The reference reproduces the POP thread's two-sphere numbers exactly (20/20, 20 robust, 115/160 plans).
- **HC1 (raw cover) passes**: 20/20 LIFT-HELD, 37% feasible, 20/20 P0 (18 robust), solve 12.9 vs 15.3 s.
- **Plain LP: degenerate optimum (section 5 row 1).** One slot is put half on +y and half on -y: the convex hull of the two
  face cones contains a pure vertical force, so a single pad "lifts" the cube and the other pad is never asked to touch
  (seed 1: R prior = free on every step). Above uniform (10 vs 0) but far below the moments.
- **What the moments have that the LP lacks (analysis, then tested):** the order-2 relaxation multiplies the balance rows
  by the mode indicators (localizing products), i.e. it requires balance *in every conditional world* "pad i on face j".
  The LP analogue is a Sherali-Adams level-1 lift: per world, conditional copies of all forces / activities, own slot
  fixed, balance with gravity scaled by the world's mass, copies summing to the unconditional variables
  (`wrench_lp_sa1`, 3084 variables, 35 ms). It returns exactly the moments' content: L on +y, R on -y from their reach
  steps on, squeeze 0.53 N with mg/2 vertical per pad (moments: ~0.5 N, mg/2).
- **SA-1 failure signature: no timing diversity.** The prior is (near) 0/1, so FFBS gives 1-10 distinct sequences and every
  plan is the earliest-possible grasp (all top-8 costs equal, 9.50 on seed 0). The same early plan is one of the
  moments arm's plans and fails P0 there too (seed 0: 0.0117); the moments' later-grasp plans are the ones that transfer
  (earlier finding: earliest-grasp plans suffer servo lag). So the LP has the right *which-face* content; the moments
  additionally spread mass over *when*. Tests running: SA-1 with L-infinity reach times (the model bounds each axis
  separately: Euclidean reach overestimated the approach by one step), SA-1 mixed 20% with uniform, and SA-1 as a
  mixture over nominal-path start times t0 in {0, 2, 4, 6} (uncertainty over the object path, D-path).

Coordination (16:20): the POP thread (session ...-8f) stopped its own H200 grip3d attempt after the supp-cover result
and left grip3d / 3D gripper work to this session. grip3d's default pad_dz = 0.02 (both pad spheres on the face) is what
the g3s_Y run uses (kw {}). The POP thread is on AllegroScrewdriverLift20H.

### E1 update 16:35 — HB1 PASSES on Aligned with the path-time mixture of SA-1 LPs
| arm | LIFT-HELD | Markov feasible | P0 solved | robust | plans solving |
|---|---|---|---|---|---|
| plain LP, gamma 0 | 8/20 | 38% | 8/20 (8/8 seeds with a plan) | 8 | 59/64 |
| **SA-1 mixture over nominal-path start t0 in {0,2,4,6} (sa1d)** | **20/20** | 69% of 32 | **17/20** | **15** | 23/160 |
- HB1 bars (LIFT-HELD >= 18, P0 >= 16, >= 10 robust): met. Prior cost ~4 x 35 ms per seed on CPU (vs ~15 s GPU root).
- Gap to moments remains in breadth (23 vs 115 plans solving): per-seed best plans transfer, but fewer of the sampled
  plans do. CubeLift s40-79 (sa1d_Y) queued.
- Reading: the oracle content needed for the grasp family = conditional (per-mode) wrench balance + uncertainty over
  WHEN the object moves. Both are expressible in an LP; neither needs the polynomial geometry description.
| SA-1, L-inf reach (sa1i) | 16/20 | 61% of 3 | 16/20 (16/16) | 13 | 60/98 |
- L-inf reach (the model's per-axis speed bound) makes the LP's timing right: 61% of its few plans transfer (vs 21% for
  Euclidean SA-1, 14% for sa1d), but only ~3 candidates per seed -> 4 seeds lose the lift at rounding. Combination
  sa1id (L-inf reach + path-time mixture) queued for A and Y.

## E8.1 3D gripper: grip3d with the supp cover, GripperCubeLift s40-79
- Root N 12, 40 seeds, H100 7465430 (shared with E3 and the backbone runs): setup 224 s, solve 10.1 s/seed median (50 its),
  peak GPU 1.6 GB, host 5.0 GB. (auto cover: setup 1466 s then OOM > 69 GB.)
- KSEED transfers the hand-written grip3d witness to GripperCubeLift s40-43: 4/4 solved, 4/4 robust at dt/2; the IK
  finds the wrist yaw (= cube yaw to 1e-5) with no pinch-plane rule.
- Markov rounding (pop_round, grip3d classifier) + KSEED P0: queued on CPU slice 7465437 after E4.
| **SA-1, L-inf reach, 20% uniform mix (sa1m)** | **20/20** | 35% of 32 | **20/20** | **17** | 65/156 |
- sa1m (generated after the reach-metric default became L-inf) is the best LP arm: 20/20 solved, 17 robust vs moments
  20/20, 20 robust; same Markov feasible fraction (35%). Within noise on solves; 3 fewer robust (2/20 is noise).
  sa1m_Y queued on slice 7465437 (q_e1c) — the CubeLift check of HB1.
- CubeLift s40-79 reference rerun (moments, auto, auto_Y): 40/40 LIFT-HELD, 41% feasible, P0 40/40, 27 robust, 213/320 plans
  — reproduces the POP thread exactly.
| plain LP, gamma 0.1, no jaw exclusion (lpnx) | see p0.jsonl (P0 hit the quota: incomplete) | | | | |

### KSEED regression (E4 dev, Aligned s0-1, top 4, moments plans): KSEED 6/8 plans solve vs xfer_grip 3/8; bounded IK
(scipy least_squares, joint limits as bounds) needed — the first projected-DLS version stalled at the jaw limits and spun the wrist.

### E2/E3/E5 support built (no results yet)
- `patches.py --section`: planar section patches of the object (stadium for the capsule: 2 straight sides shrunk by the
  upper pad sphere + 6 top arcs + 2 lower arcs, chord 1 mm); `task_kw.py`: per-seed wy0 / h_rest / lift from the MuJoCo
  task (checked = pinch seed map to 1e-17); `gen_pinch(h_rest, seedmap)`; LP adapter generic (half-space SDF, polygon
  corners, jaw-order exclusions from normals); KSEED generic normals and 3D (grip3d) plans; `e5_planb.sh` driver.
- SA-1 on the capsule picks a pinch on the lower arcs (below the equator); tall box: same side pinch as the cube.
- E3 roots done for d1 merged x {auto, supp}: setup 77 / 72 s, solve 7.8 / 2.4 s/seed, peak GPU 2.6 / 0.27 GB. The rest of
  the sweep failed on the quota. SA-1 LP size vs detail (5 seeds): faces x1/x2/x4/x8 -> 3.1k / 9.2k / 31k / 114k variables,
  0.03 / 0.24 / 7.9 / 215 s per seed: SA-1 grows ~quadratically (worlds x patches); x8 is impractical per seed.

## STOPPED 2026-12-01 ~16:45: scratch FILE-COUNT quota (1M) full
From ~16:25 every new file failed ("Disk quota exceeded"): rounding json/npz, P0 logs, lock dirs (the queues then skipped
arms as 'taken'), E3 roots, the BBCAP/BBTALL backbones. Consumers (find counts): rescue_runs 245k (fw7 73k, pi05n 66k,
gp 45k), mpm_trajopt 108k, envs 87k, gpu_stl 70k, mujodico-dev 69k, .cache/tap_sos_jax_xla 46k, xla_cache_nov_contact 44k.
This session's footprint was ~4k files (deleted its own results/geo/us, 1.8k). User: "I'll handle it". All allocations
released (H100 7465430, CPU 7465437 / 7465438 / 7466059).
Invalid / incomplete because of the quota (rerun once files can be written): sa1d_Y (36/40 rounded, no P0), lpg01_Y,
sa1m_Y, sa1id_A, sa1id_Y, supp_A, mrg_A, KS_auto_A, KS_auto_Y, g3s_Y rounding + KS_g3s_Y, E5tall, E5cap, BBCAP / BBTALL
(partial rows in results/geo/pol), E3 beyond d1-merged, E3 rounding.
Rerun order: sa1m_Y and sa1id_{A,Y} (HB1 on CubeLift) -> KS_auto_{A,Y} (HK1) -> g3s_Y rounding + KSEED (3D) -> E5 (+ backbones)
-> E3. Queue scripts: scripts/geo/q_*.sh, prior_swap.sh (delete results/geo/lock_<arm> to rerun an arm), ks.sh, e5_planb.sh, e3_round.sh.

### E1 (resumed 16:40 after the quota) — sa1id_A: SA-1, L-inf reach, mixture over path start t0 in {0,2,4,6}
20/20 LIFT-HELD, 70% of 32 feasible, P0 17/20, 16 robust, 23/160 plans. Same as sa1d (17/20, 15): the path-time mixture
gives many feasible but similar plans; the uniform mix (sa1m: 20/20, 17 robust, 65/156 plans) is the better diversifier.

## E4 KSEED (generic hand-off) — Aligned s0-19, same moments plans (rnd_auto_A), honest judge
| hand-off | solved | robust dt/2 | plans solving |
|---|---|---|---|
| xfer_grip.py (hand-written) | 20/20 | 20 | 115/160 |
| **kseed.py (MuJoCo IK + J^T F / kp feed-forward + 2 mm into the patch)** | **20/20** | **20** | **131/160** |
HK1 passes on Aligned (and per plan KSEED is better: 82% vs 72%). CubeLift s40-79 (KSEED must find the wrist yaw) queued.

### HB1 on CubeLift s40-79 (rotated pinch plane, honest judge) — PASSES
| prior | LIFT-HELD | Markov feasible | P0 solved | robust | plans solving | oracle cost/seed |
|---|---|---|---|---|---|---|
| moments, auto (reference rerun) | 40/40 | 41% | 40/40 | 27 | 213/320 | ~15 s GPU root (+128 s build) |
| **SA-1 LP, L-inf reach, 20% uniform mix (sa1m_Y)** | **40/40** | 41% | **40/40** | **25** | 97/313 | **~0.04 s CPU, no build** |
- HB1 bar for CubeLift (P0 >= 24/40) met; robust 25 vs 27 = noise (3 of 40). Remaining gap: breadth (31% vs 67% of plans).
- **Outcome rule (section 4, E1): HB1 passes -> Plan B (LP oracle) is the main line for grasp-type tasks.** Plan A is kept
  for what the LP cannot express (object detours, HB2) and as a check.
| SA-1, L-inf reach, path-time mixture (sa1id_Y), CubeLift | 40/40 | 74% | 21/40 | 10 | 29/320 | |
- The path-time mixture fails on CubeLift (21/40, 10 robust) although every seed has a LIFT-HELD plan: 74% feasible but the
  plans are near-copies (3 distinct top costs) and few transfer (9%). Diversity has to come from the sampler side (uniform
  mix), not from averaging LPs over object-path timings. sa1m is the Plan B prior from here on.

### E4 on CubeLift s40-79 (KSEED must find the wrist yaw; same moments plans rnd_auto_Y)
| hand-off | solved | robust dt/2 | plans solving |
|---|---|---|---|
| xfer_grip.py (rotated pinch plane, yaw commanded) | 40/40 | 27 | 213/320 |
| kseed.py | 40/40 | **15** | 203/320 |
- HK1 passes on solves; HR1 FAILS (robust 27 -> 15). Robust only with xfer: 41 42 45 48 49 51 52 56 58 62 65 68 69 72;
  only with KSEED: 55 57. IK error <= 0.5 mm. Hypothesis under test: the IK uses the wrist tilt joints (wrx, wry, kp 10),
  which xfer never moves (`--fix wrx,wry` option added).
- E5 tall box (generated model from the section patch list + sa1m LP prior, no hand-written model): rounding 20/20 LIFT-HELD,
  35% of 32 feasible; KSEED P0 running.

## E5 new shapes, Plan B end to end (section patches -> gen_pinch -> sa1m LP prior -> Markov -> KSEED P0), honest judge
| task s0-19 | honest backbone (fpjmr quick) | Plan B: LIFT-HELD | P0 solved | robust dt/2 | plans solving |
|---|---|---|---|---|---|
| GripperTallBoxLift (5x5x8 cm box, yawed) | running | 20/20 (35% feas) | **20/20** | 9 | 87/160 |
| GripperCapsuleLift | **0/20** | queued | | | |
- KSEED robustness diagnosis (CubeLift s41 42 45 48, xfer-robust / KSEED-fragile; 8 plans each):
  | variant | plans ok | robust | 
  |---|---|---|
  | separate pre-phase (t_pre >= 0.2 s, plan compressed into the rest) | 22/32 | 0/4 |
  | + wrist tilt joints frozen | 22/32 | 1/4 |
  | **pre-phase overlapped with the plan (first knot's IK absorbs travel + yaw; full plan time)** | 22/32 | **3/4** |
  | overlapped + tilt frozen | 22/32 | 3/4 |
  Cause = timing (plan executed faster after a separate pre-phase), not the tilt. `--pre overlap` is now KSEED's default;
  KS2_auto_Y / KS2_auto_A / KS2_tall (E5 tall box with overlap) queued first. E5 tall's 20/20 (9 robust) above used 'sep'.
- KSEED with overlap (KS2) on the same moments plans: Aligned 20/20, 20 robust, 119/160; CubeLift 40/40, **19** robust
  (sep 15, xfer 27), 213/320; tall box (E5 plans) 20/20, 12 robust (sep 9), 85/160. HK1 passes on solves; HR1 still fails
  on CubeLift (19 vs 27): remaining hand-off difference to find (squeeze offset / slide feed-forward / yaw timing).

### E5 capsule, first pass: FAILED at rounding (3/20 seeds with a plan, 0 transfer) — two generator holes, fixed
1. Prior mixing put contact mass before the reach time (uniform mix ignored reach): mix now only over reach-admissible
   modes (`mix_reach`, default on).
2. Free cells of curved patches are half-spaces that intersect UNDER the object: the sampler's adjacency let pads pass
   beneath the capsule (f-y -> fbot0), IPOPT then infeasible on every sample (zw floor). Fix: the pad workspace floor
   (wrist floor ZW_MIN -> pad z >= ZW_MIN - PAD_D - h_rest) is added to every knot set of file-based patch lists and to
   the LP's obstacle (reach paths). HA1 and the cube LP regression unchanged (0.0). Capsule rerun queued.

## Results 17:35
### E5 backbones (honest judge, fpjmr quick, s0-19): GripperCapsuleLift **0/20**, GripperTallBoxLift **0/20**.
-> **HG1 passes on the tall box**: Plan B 20/20 (12 robust with KSEED overlap) vs backbone 0/20, no hand-written model.

### E8.1 grip3d (3D POP, supp cover) -> markov -> KSEED, GripperCubeLift s40-79
20/40 seeds LIFT-HELD (30% feasible); KSEED P0 **6/40**, 4 robust, 15/320 plans. Weak — and confounded by the cover:

### E3 rounding (5 pilot seeds; K32 markov in the cell model of the same detail level)
| root / prior | LIFT-HELD | Markov feasible |
|---|---|---|
| cells, auto, faces x1 | 5/5 | 32% |
| cells, supp, x1 | 4/5 | **3%** |
| merged free (A2), auto, x1 / x2 | 5/5 / 5/5 | 18% / 42% |
| merged free, supp, x1 / x2 | 1/5 / 0/5 | **1% / 0%** |
| SA-1 LP (no mix), x1 / x2 / x4 | 4/5 / 3/5 / 3/5 | 67% of 2 / 56% of 4 / 2% of 32 |
- **FA-1 signature confirmed: the supp cover makes the POP small (3D fits in 1.6 GB) but its marginals are nearly
  uninformative** (feasible 3% vs 32%; merged 0-1% vs 18-42%). HC1 passes for `raw` (merged-size cliques), not for `supp`.
  The 3D grip3d result above inherits this. Next for 3D: hybrid cover / merge_max sweep (FA-1), or the LP prior in 3D.
- A2 (merged free mode) keeps the signal (5/5, 18-42%) at half the build and solve time.
- Remaining E3 roots (auto cover; cells x2 x4 x8, merged x4 x8) lost to the quota: relaunched on H100 7466539.

### E5 capsule: generator fixes in progress (sector free cells)
Coarse bbox cells cut the arcs off from free space; fine half-space cells let one step jump around the object. Sector
cells (exterior Voronoi region of each patch: half-space cut by bisectors with its neighbours, 5 mm overlap) give a clean
ring adjacency. Rounding s0-2: s2 LIFT-HELD (upper-arc pinch ctop0 / ctop5), s0 s1 still 0 feasible — diagnosing.

### E0-c HF1 PASSES: merged free mode in REL (gen_pinch free='merged', auto), mapped to the 6-mode cell prior
mrg_A (Aligned s0-19): LIFT-HELD 18/20, 19% feasible, P0 18/20, 17 robust, 90/144 plans (ref 20/20, 20 robust).
Largest block 105 vs 136 rows, setup 71 vs 140 s, solve 6.9 vs 15.3 s/seed. -> A2 is a default for generated models.
supp_A (full E0-b supp arm, 17/20 seeds so far): LIFT-HELD 11/17, 3% feasible -> **HC1 fails for the supp cover**
(raw passes). Outcome rule (E0): A2 on by default; the split cover is NOT free -> FA-1 (merge_max / hybrid) before 3D.

### E5 capsule: kinematic pair exclusions
After sector cells, the LP still paired L on an upper arc with R on a lower arc: the pads share the wrist height, the LP had
no robot coupling (section 5 row 2). Fix as prescribed there: pairwise exclusion table from the kinematics
(`pinch_pair_exclusions`: LP per patch pair: both pad points in their knot sets, equal height, opening within the stroke).
Cube: 7 exclusions, prior unchanged (1e-16). Capsule: 95 exclusions; prior now pairs the two lower arcs. Full E5cap rerun
on 7466537; KSEED on the LP-prior CubeLift plans (KS2_sa1m_Y = fully generic Plan B chain) on 7466536.

### KSEED robustness, further (CubeLift s40-79, moments plans)
| hand-off | solved | robust | plans |
|---|---|---|---|
| xfer_grip | 40/40 | 27 | 213/320 |
| KSEED sep / overlap / ramp (xfer's travel rule, generic) | 40/40 | 15 / **19** / 15 | 203 / 213 / 200 |
| KSEED overlap on the LP-prior plans (fully generic chain) | 40/40 | 14 | 103/313 |
- Control diff on xfer-robust / KSEED-fragile seeds: KSEED's IK puts the wrist 6-8 mm off-centre along the jaw axis and
  compensates with ASYMMETRIC jaw targets (-0.018 / -0.030 vs xfer -0.024 / -0.024), plus small wrist tilts. Cause: the
  IK's redundancy resolution (regularized to the previous configuration only). A posture term toward the start pose makes
  it worse (pulls the wrist toward its start, one jaw to its limit). Open: a symmetric redundancy resolution that is still
  generic (e.g. weight by servo stiffness, or a slot-symmetry / squeeze-balance term). Not tuned further.
- Verdict HK1: passes on solves (Aligned 20/20 = xfer, CubeLift 40/40 = xfer, tall box 20/20). HR1 fails on CubeLift
  (19 vs 27 robust): keep xfer_grip for robustness numbers on the gripper; KSEED is the generic tool for new shapes / 3D.
- supp_A final (E0-b supp cover, Aligned s0-19): LIFT-HELD 14/20, 3% feasible, P0 14/20, 8 robust, 98/112 plans -> HC1 FAILS for supp (bar 18/20); raw passes (20/20, 18 robust).
- E5 tall box, uniform-prior control (same generated model + Markov sampler, rule 8): LIFT-HELD **0/20** (31% feasible, none lift) vs sa1m LP prior 20/20 -> the LP oracle is credited.

### E5 capsule after the generator fixes (sector cells + floor + kinematic pair exclusions + reach-aware mix)
Rounding: **20/20 LIFT-HELD, 65% feasible** (before: 3/20, 0-11%). KSEED P0: **0/20**, but near misses: capsule lifted
6.7 cm of 8 (final metric ~0.017 vs 0.01), a few knocked over. s0 diagnosis: plans pinch the UPPER arcs (ctop0 / ctop5,
pads 1.7 cm above the centre); in MuJoCo the capsule slides down through the grasp (z 0.110 -> 0.107 over steps 30-49, metric
0.009 at step 30 -> 0.016): an upward-facing slope + squeeze pushes the object out (section 5: "object slips"). The flat-patch,
rigid-stick abstraction does not see this. Testing deeper squeeze (KSEED delta 4 / 6 / 8 mm) on s0-5.
- Squeeze depth test (s0-5, 48 plans each): delta 2 / 4 / 6 / 8 mm -> plans solving 0 / 0 / 1 / 0; median lift 6.7 / 6.6 / 6.5 /
  6.3 cm. Deeper squeeze pushes the capsule DOWN: wedge on the upward-facing arcs. Not a hand-off issue: FA-3 ("planar
  patches too crude for curved objects": a flat rigid-stick patch hides that the contact rolls / slides on the arc).
  Next in the pipeline: P2 polish from the KSEED controls (fpjmr quick --from-us, honest judge) on the GPU (cap_p2.sh).
- E3 roots so far (auto cover, 5 seeds): cells x1 140 s setup / 15 s per seed; cells x2 365 s / 52 s, 13.4 GB GPU;
  merged x1 77 s / 7.8 s, 2.6 GB; merged x2 158 s / 26 s, 6.3 GB. x4, x8 running.

### E5 capsule P2 (KSEED best plan per seed -> fpjmr quick --from-us, honest judge, H100 7466539)
**18/20 solved** (misses s10, s11: capsule knocked over, 0.6385) vs honest backbone 0/20. 10 seeds need <= 10 s of polish.
-> **HG1 passes on the capsule too** (with the pipeline's POL stage; P0 alone 0/20 near misses, FA-3 wedge on the arcs).
dt/2 robustness of the P2 plans: finejudge running.
- capsule P2 at dt/2 (finejudge_law FJ_TC=1): robust 2 / 18 solved — the P2 capsule grasps are fragile (dt-tuned by the polish).

## E8.1 Plan B in 3D (wrench_lp3d.py: SA-1 on grip3d's 4 side faces, force + torque balance, L-inf reach around the
inflated cube above the pad floor, parallel-jaw exclusion = only opposite-normal face pairs, sa1m mix; 0.07-0.7 s/seed)
- Prior s40: L on +y, R on -y, squeeze 0.75 N, mg/2 vertical each (same content as the grip3d witness).
- Rounding (grip3d, markov K32 top 8): LP prior 13/13 seeds so far LIFT-HELD (58% feasible); **uniform prior 0/40** (29%
  feasible, no lift). KSEED P0 on GripperCubeLift pending. (Moments with the supp cover: 20/40 LIFT-HELD, P0 6/40.)

## E6 contact anywhere on the robot (fingers_planb.py; FingersSphere2dRandomizedHard one-shot, base law)
Slots = the 4 finger links; patches = 12 ball arcs (ball frame); reach sets from a 61x61 joint grid per finger (link touches
the ball iff its capsule axis is at r_ball + r_link from the centre), time = joint distance / 1 rad/s; SA-1 LP with
torque rows and required wrench = rotation damping x nominal angular velocity; links cannot share a patch; per-link FFBS
sampler; B3 mode-fixed LP; KSEED for capsule links (closest point on the link axis -> patch point; velocity-servo
controls (q_k+1 - q_k)/dt_a + J^T F / kv).
- Reach: the proximal links cannot touch the ball from any joint angle (0 reach points); distal links 138 each.
- s1 LP plan: two-finger pinch with the distal links, release and re-grasp at step 5 (patches 5/11 -> 3/9): a regrasp
  appears in the prior with no subgoal.
- P0 s0-1: 0/8 plans; ball turns 0.2 of 1.6 rad. Cause: friction 0.2 -> 3.2 N normal force needed; the velocity servos
  (kv 1, ctrl clipped at +-1 rad/s) cannot press that hard and track; the right finger stalls. Running: 24 seeds -> P2
  polish from the KSEED controls + paired V14 from scratch (base law), H100 7466539.
- E3 faces x4 (12 contact patches per pad, auto cover): merged free mode -> OOM on the H100 (failed 14 GB allocation; the
  other processes on the GPU held < 4 GB, so the model itself outgrew 80 GB); free cells x4 running at 61 GB.
  SA-1 LP at x4: 7.9 s/seed on CPU. -> The POP's growth limit on one H100 is reached at ~12 patches per contact point.
- 3D Plan B, first pass (g3lp_Y): rounding 40/40 LIFT-HELD (60% feasible; supp moments 20/40, uniform 0/40), KSEED P0
  **9/40** (6 robust, 9/320 plans; supp moments 6/40). Most rollouts never lift (median dz 0). s40 plan: pads pinch the
  +y / -y faces at OPPOSITE EDGES (x = +0.025 / -0.025), jaw axis 0.71 rad off the cube's: grip3d allows contact anywhere
  inside a face with any jaw direction (model hole), and my adapter's guess ended each pad path at the nearest patch sample
  (a corner), which IPOPT kept. Fix: guessed path ends at the patch centre (the LP's force point). Rerun g3lp2_Y running.
- Correction (E3 x4): the 61 GB process was the merged x4 root itself; it retried failing allocations and was killed at
  the 30 min cap (exit 124) without finishing setup. Merged x4 = does not fit / finish on one H100. Free cells x4 now running.
- 3D second pass (g3lp2_Y, guess ends at the patch centre): rounding 37/40 LIFT-HELD (48%), KSEED P0 4/37 (4 robust, 5/296).
  The plans still pinch at opposite EDGES: the cause is grip3d's own cost term 5e-2 (|pL - pR|^2 - 0.092^2)^2 (prefers the
  jaw near fully open), which a diagonal edge-to-edge pinch (0.080 m) satisfies better than a face-centre pinch (0.062 m);
  in the planar model the same term is harmless (jaw axis fixed). Testing `grip3d_nw` (process-local wrapper in
  pop_gen.register: same model without that term; witness feasible 7e-18) with the same LP priors.
- E6 paired baseline (V14 from scratch, one-shot, base law, H100 7466539): FingersSphere2dRandomizedHard **7/24**
  (2 3 8 11 12 20 22). P2 from the Plan B (KSEED) controls: 5/21 so far (2 3 8 11 20) — no gain yet.
- **E6 final (FingersSphere2dRandomizedHard s0-23, one-shot, base law): Plan B P0 0/24; P2 from the Plan B controls 5/24
  (median 57 s); paired V14 from scratch 7/24 (median 21 s). HW1 FAILS** (no gain over the baseline; P2's solves are a
  subset of the baseline's). What did work: the LP finds a two-distal-link pinch with a regrasp (no subgoal) and the reach
  sets correctly exclude the proximal links (the LMS plans also act with the distal links). What fails: low friction (0.2)
  needs ~3 N squeeze that the velocity servos (kv 1, +-1 rad/s) cannot hold while tracking; the hand-off rotates the ball
  0.2 of ~1.6 rad, and the polish from that start is worse than from the uninformative default.
- 3D with grip3d_nw (no opening term), same LP priors: rounding 38/40 LIFT-HELD (50%), pads now at the FACE CENTRES
  (x ~ 0, y = +-0.031). KSEED P0 **8/38** (6 robust, 11/304 plans); 180/304 rollouts lift > 6 cm (66/320 before), but the
  cube ends TILTED about the jaw axis by 16-32 deg and ~1 cm low (s40, s41): pivot in the grasp (the planar model's
  single-sphere signature). P2 polish from the KSEED controls queued for the next GPU allocation (g3_p2.sh).

## E9 scorecard (state 19:25; honest judge for gripper, base law for fingers; robust = dt/2 on the best plan)
| task (seeds) | backbone | hand-written R2P (moments + xfer) | Plan B (LP prior; + KSEED where noted) | Plan A pieces | oracle cost / seed |
|---|---|---|---|---|---|
| CubeLiftAligned (0-19) | 3/20, 0 robust (stored) | 20/20, 20 | 20/20, 17 (LP + xfer) | raw cover 20/20 (18); merged free 18/20 (17); supp 14/20 (8) | LP 0.04 s CPU vs root 15 s GPU |
| CubeLift (40-79) | 4-8/40, 0 robust (stored) | 40/40, 27 | 40/40, 25 (LP + xfer); 40/40, 14 (LP + KSEED) | | |
| TallBoxLift (0-19) | **0/20** | – (no model) | **20/20**, 12 (generated model + LP + KSEED); uniform prior 0/20 lift | | |
| CapsuleLift (0-19) | **0/20** | – | P0 0/20 (near misses) -> **P2 18/20**, 2 robust | | |
| CubeLift 3D, no pinch plane (40-79) | 4-8/40 | – | grip3d_nw + 3D LP + KSEED: 8/38, 6 robust (cube tilts in the grasp); P2 queued | grip3d supp moments: 6/40, 4 robust | 3D LP 0.07-0.7 s; grip3d supp root 10 s |
| fingers-hard one-shot (0-23) | **7/24** (V14 paired) | – | P0 0/24; P2 5/24 | | LP 1.8 s |
| old-example gate | – | – | not run (E7 needs approval) | | |
Hypotheses: HA1 pass (rows identical); HC1 pass for raw, fail for supp; HF1 pass; HB1 pass (Aligned and CubeLift);
HB2 not run (push-T); HA2: POP fails at x4 detail on one H100, SA-1 grows ~quadratically (7.9 s at x4, 215 s at x8);
HK1 pass on solves, HR1 fail on CubeLift (KSEED 19 vs 27 robust); HG1 pass on tall box (P0) and capsule (with P2), but
the capsule P2 grasps are fragile (2/18 robust); HW1 fail (fingers 5/24 vs 7/24).
Verdict (section 4 E9 rules): **Plan B useful for the grasp family** (HB1, HG1 pass; front end < 1 s/seed), with the
caveats robustness (KSEED's redundancy resolution; capsule wedge FA-3) and 3D transfer (grasp pivot). Plan A: HA1 passes,
HA2 fails at x4 (memory) -> the POP stays a cross-check / fallback for what the fixed-path LP cannot express (detours,
HB2), not the scalable line. E6 (whole-link contact): the oracle side works (reach sets, distal-link pinch with a regrasp
in the prior), the hand-off does not (low-friction squeeze vs velocity servos).
- E3 free cells x4: also killed at the 30 min cap without finishing setup (exit 124). Both x4 relaxations fail on one H100.
- E3 faces x8 (24 contact patches per pad), merged and cells: both killed by signal 9 after ~2-2.5 min during the clique
  build (host memory cgroup, 64 GB allocation), before any GPU work. E3 POP summary: x1 fine, x2 3x slower and 13 GB GPU,
  x4 does not finish on an H100 (OOM / 30 min cap), x8 does not build in 64 GB host memory. SA-1 LP: 0.03 / 0.24 / 7.9 /
  215 s per seed at x1 / x2 / x4 / x8 on CPU.
- 3D P2 (fpjmr quick --from-us KSEED controls, honest): s40-45 3/6 (driver crashed at s46, which had no plan); s47-78 rerun.
- GIF page published: https://claude.ai/artifact/UDyZ3WxNpkxK4X5QkB9prs (scripts/geo/render_geo.sh, render_geo2.sh, render_wrap.py).

## 2026-12-01 evening (user: fix the KSEED robustness gap; start cube stack, Allegro grasping, Allegro long-horizon tools)

### KSEED robustness (CubeLift s40-79, same moments plans)
| hand-off | solved | robust |
|---|---|---|
| xfer_grip | 40/40 | 27 |
| KSEED overlap (KS2) | 40/40 | 19 |
| **+ joint-limit centring 0.003 (KS4)** | 40/40 | **22** |
| + centring + tilt frozen (KS5) | 40/40 | 17 |
| + centring, no force feed-forward (KS6) | 40/40 | 20 |
| + centring, delta 3 mm (KS7) | 40/40 | 17 |
| centring 0.001 (KS8) | 40/40 | 19 |
- Joint-limit centring (classic secondary IK objective: (q - mid)/range, weight 0.003) restores the symmetric grasp (jaws
  -0.0239 / -0.0244 vs xfer -0.0241 / -0.0241; wrist y 0.0888 vs 0.089). Larger weights tilt the wrist.
- Of the 10 seeds robust only with xfer (vs KS4), 7 have a DIFFERENT best plan: part of the gap is the one-plan-per-seed
  selection. Per-plan comparison (every plan through both hand-offs at dt and dt/2) running: handoff_perplan.py.

### New runs
- Allegro bar (AllegroBBarLift20H, s0-19): LP prior swapped into the POP thread's planar model pinch_allegro (same rounding,
  same xfer_allegro with track 3 + ILC 2, top 4). Arms ALGLP (LP prior) and ALGUNI (uniform). Reference (POP thread):
  moments prior 20/20, 20 robust.
- Cube stack (GripperCubeStack, s0-19; backbone 0/120 earlier, push basin): `grip3d_stack` = grip3d with goal at B's top in
  A's frame, no opening term, B as a quadratic dome obstacle (cz >= h + kap (R^2 - d^2), = 3h at d = 0); 3D LP prior along
  the straight path; KSEED applies the task's goal yaw along the carry (KSEED_YAW_GOAL=1, up to ~2.6 rad), centring 0.003.
  Arms STKLP / STKUNI.
- Per-plan hand-off comparison (CubeLift, all 320 moments plans, dt and dt/2, honest): xfer 213 ok, 133 robust (62%);
  KSEED (centring 0.003) 212 ok, 107 robust (50%); seeds with >= 1 robust plan 37 vs 36. Paired (198 plans ok under both):
  robust both 91, xfer only 34, KSEED only 11. -> The per-seed gap (27 vs 22) is mostly plan selection; a per-plan gap of
  ~12 points remains. Testing centring + ramp / + separate pre-phase.
- Allegro bar, LP prior (ALGLP): rounding 20/20 LIFT-HELD, 95% of 32 feasible; xfer_allegro (track 3 + ILC 2) running.
- KSEED timing with centring: overlap 22 robust (KS4), ramp 16 (KS9), separate pre-phase 16 (KS10). Default now: overlap +
  centring 0.003.
- **Allegro bar (AllegroBBarLift20H s0-19, honest), LP prior in pinch_allegro + POP thread's xfer_allegro (track 3, ILC 2,
  top 4): 20/20 solved, 20/20 robust at dt/2** = moments reference (20/20, 20). Rounding 20/20 LIFT-HELD, 95% feasible,
  LP 0.03-0.6 s/seed vs root 35 s/seed + 206 s build.
- **Allegro screwdriver (AllegroScrewdriverLift20H s0-19, honest), LP prior (rolling support: no sideways support force) + xfer_allegro (track 3, arrival 4, ILC 2, top 4): 20/20 solved, 20/20 robust, 80/80 plans** (100% of candidates feasible). Moments reference (POP thread): 20/20, 20 robust, 72/80; backbone 1/20.
- Allegro tool lifts (phase 1 of the long-horizon tasks; tasks <Tool>Lift from handoff_2026-11-29_tools: same scene and start,
  goal = tool lifted 8 cm, any orientation, 75 steps at dt 0.04): `pinch_allegro_tool` (pinch_allegro with per-seed handle
  radius / axis height / mass / support from tool_kw.py: pen rolls on its axis spheres, brush and spatula slide; the pinch
  plane goes through the handle centre, spatula offset -9 cm along the axis); `xfer_tool.py` = copy of the POP thread's
  xfer_allegro.py generalized to the tool bodies (theirs untouched). Arms PENLP / BRLP / SPLP; paired honest backbones
  PENJ / BRJ / SPJ (tool_fast FEFF=1 quick, s0-9) on H100 7467959.

### Results 21:00
- **Cube stack (GripperCubeStack s0-19, honest)**: LP prior rounding 16/20 LIFT-HELD (40%); KSEED (goal yaw along the carry,
  centring) P0 **6/20 solved, 2 robust**, 9/128 plans. Uniform prior 0/20 lift, 0/20 solved. Backbone earlier: 0/120 (push
  basin). First stack solves on this line; P2 polish next.
- **3D cube lift P2** (grip3d_nw plans, KSEED controls, fpjmr quick --from-us, honest): 21/38 solved (3/6 + 18/32) vs P0 8/38.
- **Pen tool-lift (PENLP)**: rounding 20/20 LIFT-HELD (16%); xfer_tool 0/20: the pen never moves (final 0.6384 = untouched on
  every plan). Trace s0: plan lifts the pen by step 6 (hand starts right above it, short reach); in MuJoCo the wrist reaches
  z 0.125 at k 15 (tips 1.5 cm / thumb 5 mm away) and goes back up with the plan: the tool scenes' finger servos are kp 1
  (bar 3) at dt 0.04. Section 5 "slots arrive late" -> per-actuator-group speed bound `dtip` 0.01 / 0.005, s0-3 (running).
- Tool baselines (PENJ / BRJ / SPJ): first launch failed (the driver needs <Task>Heavy100, which exists for <Tool>LiftH);
  rerun on the held variants.
- Tool lifts (honest, s0-19): rounding fine (pen 20/20 LIFT-HELD 16%, brush 20/20 16%, spatula 20/20 98%), transfer fails:
  pen 0/20 and brush 0/20 (tool never touched, final 0.638 on every plan), spatula 0/20 (median 0.673, some rollouts move it
  up to 0.23 m). Pen with the fingertip speed bound dtip 0.01: still untouched, no side ever within 0.5 mm (arrival
  detection finds nothing); dtip 0.005: no lift plans. The tool scenes run at dt 0.04 with finger servos kp 1; the bar /
  screwdriver successes are on the 20H variants (dt 0.02, finger kp 3). Making 20H-style tool variants = new task classes
  (handoff section 9 item 5: the user's decision). Not done.
- Tool-lift honest baselines (PENJ / BRJ / SPJ, held variants, s0-9): running at the time of writing.

### dt-0.02 tool lifts (user approved 2026-12-01 ~21:30)
- Brush and spatula dt-0.02 lifts already existed (clean_tasks.py, handoff_2026-11-30_allegro: <Tool>Lift20 = 150 steps at
  0.02, held ...Lift20H, Heavy100 / 10 planning models; AllegroScrewdriverLift20H is the same family). The pen was missing:
  `scripts/geo/geo_tasks.py` builds AllegroPenBoardLift20 (+H, +Heavy) with the identical construction; start / goal equal
  the dt-0.04 lift exactly. Finger servo gain unchanged (kp 1 in the tool scenes).
- Registration for the baseline driver without touching shared files: `plfv_geo.py` (plfv_dump.py + geo_tasks, as
  plfv_r2p.py), `run_dump_geo.sh` / `tool_fast_geo.sh` (copies pointing at it). xfer_tool.py imports geo_tasks.
- Arms: Plan B transfer of the SAME LP-prior plans (time-step free abstract plans) on the Lift20 tasks: PEN20 / BR20 / SP20;
  paired honest backbones PEN20J / BR20J / SP20J (tool_fast_geo FEFF=1 quick, s0-9) on H100 7467959 (the dt-0.04 baseline
  runs were stopped).
- dt-0.02 transfer (same LP-prior plans): **spatula 20/20 solved, 60/80 plans, 0 robust at dt/2 (= 0.01)** (dt 0.04: 0/20); pen 0/20, still never touched (final 0.6384 on every plan) -> the pen failure is not the time step.
- dt-0.02 brush: 0/20, untouched (as the pen). Pen trace at dt 0.02 (s0): the tips do get over the barrel (thumb 7 mm, finger
  group 16 mm away at k 30) but close too slowly (finger servos kp 1); the plan's lift raises the wrist from k ~40 before
  contact, and the arrival correction never fires (no side within 0.5 mm). The spatula works because its handle is raised
  2 cm on the knob; pen and brush handles lie on the table. Testing the dtip 0.01 plans (slower fingertips in the model) on
  the dt-0.02 pen, s0-3.
- **Cube stack P2** (KSEED controls -> fpjmr quick --from-us, honest): **10/20 solved** (10 of the 16 seeds with a plan; s3, s14 unchanged hand-offs) vs backbone 0/120 earlier (push basin). dt/2 check running.
- Cube stack P2 at dt/2: 2/10 robust (s8, s15); the other 8 solves are near misses at dt/2 (0.012-0.038), not collapses.
- Pen dt 0.02 with the dtip 0.01 plans (PEN20D01, s0-3): 0/16 plans, still untouched. Slower fingertips in the model do not fix the pen; open.

### Fixes 1-3 (user: go ahead, 2026-12-01 evening)
1. Robust plan selection (`--select robust` in xfer_tool.py and kseed.py): every plan that solves at dt is also rolled at
   dt/2; key = max(dt, dt/2) for solving plans, 10 + final for the rest (a fragile solve still beats a miss).
2. Arrival correction when NEITHER side reaches the tool (xfer_tool.py arrival_ilc): hold the wrist at its planned
   contact-time pose `lift_delay` longer (+0.2 s per pass, max 0.8 s; env LIFT_DELAY_STEP / LIFT_DELAY_MAX) while the finger
   targets keep closing; once a side arrives the existing late-side advance takes over. Runs use --arrival 8.
   Cause it addresses: pen / brush scenes have finger servo gain 1 (bar, screwdriver, spatula: 3; same handle height).
   **Pen lift dt 0.02: 0/20 -> 20/20 solved, 20/20 robust, 80/80 plans (PEN20F). Brush: 0/20 -> 20/20, 20/20 robust,
   80/80 (BR20F).** Lift delay fired on every plan (pen s0: 0.4 s, both sides arrive on the same step).
   Spatula (SP20F): 20/20 solved, robust 0 -> 3 (only 3/80 plans robust at all).
3. Spatula dt vs dt/2 (diag_spatula.py, s1): same grasp forms at both steps (contact 0.7 s, lift to ~80 / 78 mm); the
   effective contact time constant is 0.04 s in both (not a dt-tuned contact). The controls are constant from step 100
   on; at dt/2 the tool slips (78 -> 71 mm) and drops in the last 0.1 s. Total tip normal force 0.2-0.25 N for a 60 g
   tool: the fixed 12 mm squeeze offset is too weak with gain-3 finger servos. Testing --sq-extra 0.02 / 0.03 (SP20Q*).
- KSEED robust-selection reruns (KSR_*: CubeLift, tall box, stack, 3D) running on c8.
- Fix 1 on KSEED P0 (same plans, robust selection): **CubeLift 40/40, robust 22 -> 36** (KSR_auto_Y); **tall box 20/20,
  robust 12 -> 20** (KSR_tall); stack 6/16, 2 robust (unchanged); 3D 8/38, 6 robust (unchanged): stack and 3D seeds rarely
  have more than one solving plan. Note: the xfer_grip reference (27 robust) used dt-only selection; it would gain too.
- Spatula squeeze depth (robust selection, --arrival 8): sq_extra 0.012 -> 20/20, 3 robust; 0.02 -> 15/20, 0 robust; 0.03 -> 0/20. Pushing harder breaks the grasp; spatula robustness stays open (next: squeeze from the planned normal force via the finger Jacobian and servo gain, not a fixed offset).
- Force-based squeeze (xfer_tool.py --force-gain FG): on contact steps the IK target stops 2 mm inside the surface
  (sq_geo) and the finger joint targets get + FG * J^T f / kp, f = the plan's contact force (finger group split over 3 tips;
  thumb), J = fingertip position Jacobian in the wrist frame, kp = finger servo gain. Spatula s1 (4 plans): FG 1 -> all 4
  robust (dt/2 0.006-0.007; geometric squeeze: 0); FG 2 -> 4 solve, 3 robust; FG 4 -> solve at dt, all drop at dt/2.
  Running: spatula s0-19 FG 1 / 1.5; pen and brush FG 1 (does one setting serve all tools?).
- **Spatula lift dt 0.02, force-based squeeze FG 1 (+ lift delay + robust selection): 20/20 solved, 20/20 robust, 80/80 plans solve, 76/80 robust** (geometric squeeze: 20/20, 3 robust, 3/80 plans robust). FG 1.5: 20/20, 20 robust, 66/80 plans robust. Pen / brush at FG 1: running.
- Force-based squeeze FG 1 on pen / brush: pen 20/20, 20 robust (75/80 plans robust; geometric 80/80); brush 20/20,
  20 robust (72/80; geometric 80/80). **One setting covers all three tools: pen, brush, spatula lifts at dt 0.02 all
  20/20 solved, 20/20 robust.** xfer_tool.py now defaults to --force-gain 1 (0 = old geometric squeeze). Not re-checked
  with FG 1: Allegro bar and screwdriver (run with the POP thread's xfer_allegro.py, which keeps the geometric squeeze).

## Automatic geometry (HANDOFF_auto_geometry.md), started 2026-12-01 evening
- A1 scene extraction (scripts/auto/scene.py): HA1 pass on 7 tasks (details in the handoff, section 6).
- A2 kinematic sampling (scripts/auto/kin.py): gripper jaw structure recovered; on the Allegro, thumb-finger, finger-finger
  (scissor) and palm-finger pinches are all feasible by distance and squeeze capacity. Decision needed before A4: allow all.
- **dt-0.02 tool-lift honest backbones (tool_fast_geo FEFF=1 quick, s0-9): pen 0/10 (9 untouched, 0.638), brush 0/10 (best 0.024, 0.08), spatula 0/10 (best 0.014, 0.033, 0.044).** Plan B with the fixes: 20/20, 20 robust on each.
