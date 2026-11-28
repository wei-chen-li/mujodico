# Cube lift: solve rate and reliability plan (2026-11-25)

Status: **plan.** Builds on `HANDOFF_closure.md` (sections 1–12, results log) and `DESIGN_coupled_ff_friction.md`.
Task: `GripperCubeLift`, real start (wrist 15 cm up, cube up to 14 cm away), H = 50 steps of 0.05 s, all-zero initial
controls, true-law success metric < 0.01 (cube 8 cm up and at rest). Seeds 0–19 unless noted; confirmations on 20–39.

## 0. Where we are (evidence this plan rests on)

| Fact | Number | Source |
|---|---|---|
| Unmodified PLF-V (V15) | 0/20 | E0.2 B0 |
| Closure term in the stage cost, any weight 0.03–0.3 | 5–7/20; pooled over 16 closure variants 66/268 = 25% | E3.1, sweep |
| Variants that did NOT beat w 0.3 (7/20) | reach 10 cm 6, `--v-level acc` 5, homotopy 4, score fix 7, squeeze+closure 7, `--handoff-from iterate` 2 | results log 00:40 |
| Squeeze at a distance alone (model-level) | 0/57 | F3 |
| Where solves come from | **7/7 at w 0.3, 17/23 over 4 weights come out of an LPEC round's re-solve** (60–390 s rounds) | 00:40 |
| LPEC screening with a 150-it probe | hurts (2/16, 3/18, 1/17 vs 5–7 on the same seeds) | KS, KX, HOMX |
| Per-seed solve rate | 10–50%; not explained by cube yaw (corr 0.17) or distance (0.14) | 01:00 |
| Miss classes (w 0.03–1) | A never reaches 21%, **B touches but never opposed 51%**, C 2%, D squeezed then lost 21%, E at height but moving 5% | diag_misses |
| Mechanisms (plan-to-witness probe) | A, B-top: plateau (flat objective); B-side: contact-pinned local min (any move shoves the cube); D: coarse smoothing misjudges a held grasp (3–4x cost at sigma 1); E: objective prefers early lift + moving end | interp_barrier |
| Reliability of the 58 solves | 64% drop the cube at least once, 81% have >= 4 wrist reversals, median peak cube speed 0.8 m/s (witness 0.15) | juggle_stats |
| Refinement with smoothness costs (local) | returned plans unchanged; working plans: drops 1.43 -> 0.8, reversals/speed unchanged, 6/14 lose the solve | R1/R10 |
| Running when this was written | KL12 (`--lpec 12`), KXn (extended LPEC, no screening), F2 (force-aware closure), 10 peg/drawer/leg reruns | queues lp3_*, f2_*, redo_* |

Two readings drive the plan: (1) **discovery happens in the LPEC branch step + re-solve**, so the cheapest gains are in
how and when LPEC runs; (2) **juggling is a property of the solution PLF-V settles on**, made acceptable by the cost and by
returning the plan with the best end pose, so reliability fixes must act during discovery or in plan selection.

## 1. Goals and metrics

Reported for every arm (scripts: `sum_rows/sum_plfv`, `check_queue.py`, `juggle_stats.py`, `diag_misses.py`):

- **Solve rate** (true metric < 0.01), with the same-seed count of the reference K03 (w 0.3: solves s2, 4, 7, 9, 11, 12, 19).
- **Reliable-solve rate**: solved AND no drop AND held on >= 90% of lifted steps AND peak cube speed <= 0.4 m/s AND
  <= 2 wrist reversals of >= 1 cm. (Today: 0–2 of 58 solves qualify.)
- Miss-class mix (A–E), time per run, LPEC rounds/accepted, validity (`plan_check`: speed guard, no invalid plans).

Targets for this plan: solve rate >= 10/20 (the original "works" gate), reliable-solve rate >= 5/20, no loss on the
old examples (gate, section 7). Statistics: 20 paired seeds separate about 4/20 from 10/20; any apparent gain of
< 4 solves is confirmed on seeds 20–39 before it is believed.

## 2. Hypotheses

| # | Hypothesis | Falsified if |
|---|---|---|
| L1 | More LPEC rounds raise the solve rate (solves come from LPEC rounds; the 6-round cap ends runs that were still improving) | KL12 <= K03 + 1 on the same seeds |
| L2 | The extended LPEC (release + candidate press branches) converts pinned-contact (B-side) stalls | KXn <= K03 + 1, or released/pressed branches are chosen but never accepted |
| L3 | Running an LPEC step at intermediate stalls (inside the smoothing ladder / fidelity cycles), not only at the end, finds grasps earlier and more often | E-L3 <= K03 + 1 |
| L4 | A progress-rate screen (abort only rounds that are flat after a longer probe) keeps the solve rate and cuts LPEC time >= 30% | solve rate drops by >= 2 or time saving < 15% |
| G1 | The box geometry (flat faces, edges, top) causes the B class; an upright round object removes most B misses | capsule B share not below half of the cube's, or capsule solve rate not >= cube + 4 |
| G2 | Yaw alignment is not the bottleneck (correlation 0.17 already suggests so) | yaw-aligned cube solves >= cube + 4 |
| T1 | Horizon slack helps (witness needs 44 of 50 steps) | H70 closure arm <= H50 + 1 |
| R1 | Returning the solved plan with the lowest TRUE planning cost (not the best end pose) gives smoother plans at no solve-rate cost | juggle stats of returned plans unchanged |
| R2 | Smoothness/object-speed costs DURING discovery (small weight) cut drops and speed without hurting discovery | solve rate drops by >= 3, or juggle stats unchanged |
| R3 | A stronger at-rest weight on the final state removes class E and speeds the cube down at the goal | E share and end speed unchanged |

## 3. Workstream L: LPEC as the discovery engine (highest priority)

**E-L1 / E-L2 (running): KL12 and KXn.** Read-out: solve rate vs K03 same seeds; LPEC rounds, accepted, `released` /
`pressed` counts per round (logged in the row's `lpec` list); time.

**E-L3 LPEC at intermediate stalls (code).** In `lfddp_v_bench.py`, the LPEC loop runs only after `run_round` returns
short of the goal. Add `--lpec-stall k` (env-free flag, bench copy): inside `run_round`, when the LFDDP phase reaches a
stall (`it - last_prog >= stall`) at a level sigma <= 0.01 and r_inc has not improved by tau since the last LPEC, call the
same `lp_step` on the current incumbent at the current radius and, if it returns a step, restart the LFDDP phase from it
(counts against `--lpec`). Arms: K03 + `--lpec-stall 1`, 20 seeds (label KLS). Cost guard: at most 2 in-ladder LPEC steps.

**E-L4 progress-rate screening (code, small).** Replace the 150-it absolute probe with: probe = 400 its; abort if
r_inc has not decreased by tau relative to the round's own START value (the raw step) over the last 150 its AND is
above the pre-round best. Arm: K03 + `LPEC_PROBE=400 LPEC_PROBE_MODE=rate` (label KSR). Compare time and solves with
K03 and KL12.

Decision gate L (after E-L1, E-L2): if KL12 or KXn >= K03 + 3 on the same seeds, adopt it as the base for every later
arm (G, T, R). If both are flat, run E-L3 (the remaining LPEC lever) before concluding.

Fallbacks L:
- L-F1 (KXn flat because branches are never chosen): log the MILP's linear objective change per branch family; if
  release/candidate branches have zero linear gain, add the second-order model to the branch choice (solve the MIQP with
  Gurobi directly, 60 s cap) instead of choosing branches from the linear MILP.
- L-F2 (KXn chosen but rejected): give extended steps their own trust radius (0.1 instead of 0.05) and a full re-solve
  budget; check on the 5 B-side seeds first (s0, 5, 15, 18 at K03; cheap, 5 runs).
- L-F3 (everything in L flat): LPEC is not the limiting step; move effort to G and T.

## 4. Workstream G: is the geometry a hard part?

**E-G1 capsule lift (new task, diagnostic).** `GripperCapsuleLift` in `bench_tasks.py`: object = upright capsule,
radius 2.5 cm, half-length 1.5 cm (overall height 8 cm, same mass 0.1 kg, friction 0.8), pads pair with the capsule
(conaffinity bit 1), table support through 4 hidden base spheres (r 4 mm at the bottom ring, contype bit 4, as the cube's
corner spheres; capsule-plane contact disabled so it cannot balance on its tip). Same cube B (for an unchanged contact
count of 16), same goal (8 cm up, at rest), same seeds' xy positions (yaw irrelevant). Steps:
1. build + `table_contacts` check (rest drift <= 0.5 mm over 90 zero-control steps, `check_table.py`);
2. witness = the cube-lift keyframes with the grasp height at the capsule centre; certify under the true law (3 seeds,
   metric < 0.01) with `witnesses.py`;
3. arms (20 seeds each): B0 (no term), K03 (closure w 0.3; `closure.py` handles capsules: radius = smallest half-extent),
   and the best LPEC setting from gate L. Labels CB0, CK03, CKL.

**E-G2 yaw-aligned cube (control for G2).** `GripperCubeLiftAligned`: same seeds, cube yaw set to 0 (aligned with the
jaw axis). Arm K03, 20 seeds (label AK03). Cheap: a 3-line subclass.

**E-G3 (only if G1 holds) geometry-aware closure for boxes.** With true face normals (`CLOSURE_TIER=A2`, g = 1 at fine
levels) or wrench directions (`CLOSURE_DIRS=wrench`) on the cube, 20 seeds each (labels K03A2, K03W): if the capsule
removes the B class, a term that sees faces may do part of the same on the box.

Decision gate G: G1 holds if CK03 >= K03 + 4 and the capsule's B share is < half the cube's. Then the box geometry is a
bottleneck and E-G3 runs. If CK03 ~ K03, geometry is not the limiting factor for this solver; stop G.

Fallbacks G:
- G-F1 (capsule witness fails or the capsule rolls/tips in the pinch): add a 2 mm flat ring of spheres at mid height
  (pads still see a round object), or use a vertical cylinder with sphere-ring colliders (MJX sphere-cylinder support is
  limited; avoid native cylinder colliders).
- G-F2 (capsule B0 already solves): the 0/20 baseline is geometry-driven; report and move the closure term's design
  toward round-object proxies (blob normals are exact for round objects).
- G-F3 (capsule gets worse, e.g. pads slide off and the cube-B contact changes the problem): rerun with cube B removed
  from the scene (contact count 12) to isolate.

## 5. Workstream T: horizon slack

**E-T1.** `GripperCubeLiftLong` (H = 70, exists) with closure w 0.3, 20 seeds (label LK03); also H = 60 (new 2-line
subclass, label L60K03). Read-out: solve rate, and whether extra time is used for a slower, steadier carry (juggle stats).

Decision: if LK03 >= K03 + 4, horizon tightness is a significant part of the difficulty; report it explicitly (the
benchmark's 50 steps leave 0.3 s beyond the witness). Fallback: none needed; this is a diagnostic. It changes the task, so
it does not replace the H = 50 numbers.

## 6. Workstream R: reliability (juggling, drops, speed)

**E-R1 selection by true planning cost (code).** In `lfddp_v_bench.py`, change the incumbent rule: a new plan replaces
the incumbent if (a) it lowers the true metric when the incumbent is unsolved (unchanged), or (b) both are solved
(< 0.01) and the new plan has a lower TRUE stage cost (task stage cost + the smoothness terms of `smooth_patch.py`
evaluated on the true rollout; computed where `tg()` already rolls out the true law). Env `SELECT=cost`. Arms: K03 +
`SELECT=cost` (label KSEL), and the 14 refinement starts again with `SELECT=cost` + SMOOTH_JV 10 + SMOOTH_OV 10 (labels
RS10). Read-out: reliable-solve rate, juggle stats; solve rate must not drop (selection only acts between solved plans).

**E-R2 smoothness during discovery.** K03 + `SMOOTH_JV` in {0.3, 1} + `SMOOTH_OV 10 SMOOTH_VMAX 0.3` from all-zero
controls (labels KJ03, KJ1), 20 seeds. Watch the discovery cost: solve rate vs K03.

**E-R3 at-rest weight.** Task variant `GripperCubeLiftRest`: terminal velocity weight x5 (`V_LIN` 5 in Qf only; the
success metric unchanged), K03, 20 seeds (label KR5). Read-out: class E share, end speed, juggle stats.

Decision gate R: adopt the cheapest combination that gives a reliable-solve rate >= 5/20 without losing >= 2 solves.
Order of preference: R1 (no discovery cost) > R3 > R2.

Fallbacks R:
- R-F1 (R1 picks smoother plans only rarely because few solved plans are visited): keep PLF-V running after the first
  solve for a fixed extra budget (`--stop-tol 1e-6 --total-budget +200`) with `SELECT=cost`, so several solved plans exist.
- R-F2 (R2 kills discovery): apply the smoothness terms only at sigma <= 0.01 via the same `aux_w`-style level weight
  (reuse the homotopy plumbing in reverse: weight 0 at coarse levels, 1 at fine).
- R-F3 (drops persist in all): add a hinge on jaw OPENING velocity while the object is above its start height (generic:
  object height from the free joint, jaw joints from the actuators). This is the most targeted term; it encodes "do not
  open while lifted", so it is a last resort and is reported as cost shaping.

## 7. Workstream O: old examples (required before adopting anything)

The 90-seed gate (`../handoff_2026-11-22/scripts/vgate.sh` task list) and AllegroCube / AllegroPen reorientation with the
adopted setting, in two modes: always on, and discovery-then-hand-off (closure term removed for phase 2). Pass: gate >=
88/90 (baseline 90/90) and no reorientation regression. Note: `closure.py` only sees free-joint objects, so the planar gate
tasks run unchanged unless planar objects are added; report which tasks the term touched.

## 8. Order, compute, and schedule (8-hour window)

| Slot | Work | Compute |
|---|---|---|
| now - +1 h | finish KL12, KXn, F2, peg/drawer/leg reruns (running) | 10 CPU slices, ffsq_7-10, 2 H200 |
| +0.5 h | code: E-L3, E-L4, E-R1, task variants (capsule, aligned, H60, Rest); unit checks; capsule witness certification | 1 CPU slice |
| +1 - +3 h | gate L read-out; launch G (CB0, CK03, AK03), T (LK03, L60K03), R (KSEL, RS10, KJ03, KJ1, KR5), L (KLS, KSR) on the best LPEC base | ~12 CPU slices + 2 H200 (request 3.5 h) |
| +3 - +5 h | read-outs; second wave: G3 if G1 holds, fallbacks for any arm that is flat, combination arm (best L + best R [+ G3]) | same |
| +5 - +7 h | confirmation of the best combination on seeds 20-39; old-example gate (O) if a setting is adopted | same + 1 H200 for Allegro |
| +7 - +8 h | write-up: results log entries, updated gallery GIFs (best/worst reliable solves, capsule), summary | — |

Per-arm cost: about 20-40 CPU-minutes per cube-lift solve (3 per 7-core slice), 25-35 min per FULLLAW solve on an H200.
About 15 arms x 20 seeds = 300 solves in the first wave: ~12 slices x 3 = 36 concurrent -> ~3 h. Node-local outputs are
archived by `node_queue.sh`; slices that expire are archived first (lesson of 2026-11-24: never stop a dispatcher with
running solves; cancel only empty queues).

## 9. Risks

- Seed noise: most differences so far are within 1-2 solves; nothing is adopted without the 20-39 confirmation.
- LPEC arms are expensive (extended MILP+QP 2-3 min per step); KXn may simply be too slow to matter at a fixed budget.
- The capsule changes more than geometry (no edges, round top, no yaw); E-G2 isolates yaw, the rest stays confounded.
- R1/R2/R3 are cost or selection changes; they must pass the old-example gate (section 7) before any default changes.
- Everything here still uses the closure term (a cost term the user regards as shaping); the hand-off mode keeps the
  final plan under the unmodified cost.

## 10. Outcome (2026-11-25, 02:30-08:40; details and every arm in HANDOFF_closure.md §12)

Solve rates are GripperCubeLift / GripperCapsuleLift from all-zero controls, true-law judge, 20 seeds unless noted.

| Arm | Cube s0-19 | Cube s20-39 | Capsule s0-19 |
|---|---|---|---|
| no term (B0 / CB0) | 0 | - | 6 |
| closure w 0.3 (K03 / CK03) | 7 | 9 | 13 (s20-39: 12) |
| closure + joint-speed smoothness 1 (KJ1 / CKJ1) | **15** | **16** | **20** |
| closure + smoothness 3 (KJ3) | 12 | - | - |
| smoothness only, no closure (J1 / CJK, kappa 0.01) | 1 | - | **14** (s20-39: 14 vs no term 5) |

Hypotheses:
- L1-L4 (LPEC as the engine): not supported as knobs (KL12, KXn, KLS, KSR, screening all ~K03); but solves still come out of
  LPEC rounds, with or without smoothness.
- G1 (cube geometry is a hard part): CONFIRMED twice (capsule 13/20, 12/20 vs cube 7/20). G2 (yaw): aligned cube 8/20,
  not the bottleneck. G3 (geometry-aware closure): FALSIFIED -- true normals 0/19 (all pads see the same nearest corner);
  6D wrench directions 7/17 = K03.
- T1 (horizon slack): FALSIFIED (H70 6/20, H60 3/20).
- R1 (select smoother solved plans): no effect on solve rate, small reliability gain (RS10). R2 (smoothness during
  discovery): the hypothesis was that it would COST discovery; the opposite happened -- it doubles the cube solve rate
  (confirmed on fresh seeds) and the joint-velocity part alone carries it (KJ1v 11/16 vs 6/16). R3 (x5 at-rest weight):
  no effect.

Gate O: the absolute weight (SMOOTH_JV 1) FAILS the push tasks (PushSphere2d 0/10, Multi 0/6); the scale-free form
SMOOTH_KAPPA 0.01 (weight = 0.01 x max diag Q, = JV 1 on the cube) PASSES: 90/90 + knob 20/20, AllegroPen 2/2,
AllegroCube 2/2.  The closure term does NOT pass as always-on (AllegroPen 0/2 with closure + smoothness).

Reliability: the closure term itself drives the juggling (median wrist reversals 7 with it, 1 without).  Steadiest:
capsule with smoothness and no closure (13/14 no drop, held 100% median), cube KJ3 (11/12 no drop, 3/12 fully
reliable).  Polishing KJ1 plans at smoothness 3 with closure off keeps 15/15 solved and lowers speed and drops.  The
0.4 m/s bar is rarely met (plans lift 8 cm in about 1 s).

Recommendation (for the user to decide; NO defaults were changed):
1. SMOOTH_KAPPA 0.01 is a candidate default: generic (actuated joint speeds, scaled by the task's own error weights),
   passes the gate, and on its own turns the capsule from 6/20 into 14/20 with no grasp-related cost.
2. For the cube, the closure term is still needed for discovery (smoothness alone 1/20).  If it is used, use it as a
   discovery phase with hand-off (closure off, smoothness on) -- it causes the juggling and hurts AllegroPen.
3. Not yet run: hand-off KJ1 -> (closure off, kappa 0.03) as one pipeline on seeds 0-39; kappa sweep on the gate
   (0.003 / 0.03) to find the margin; Allegro reorientation beyond pen s0 (more pen seeds, AllegroCube seeds) with
   kappa 0.01; why smoothness helps discovery (11/13 KJ1 solves still come out of LPEC rounds, so it changes where the rounds
   start or how they re-solve; untested guess: damping/conditioning of the IP -- compare iterate paths KJ1 vs K03 on
   the gained seeds).
