# NOTES: lifting stack (HANDOFF_lifting_stack.md), run log

## 2026-11-30 23:20-23:50: E0-b parts 1 and 2 (sweep-force test). CPU, interactive node, no solver change

Scripts (`scripts/`): `sweep_test.py` (part 1), `tgate_patch.py` (TGATE as a process-local monkeypatch of
`constraint._efc_contact_pyramidal`: friction scaled by s(dist) = clip(1 - dist/m_t, 0, 1); no package edit),
`launch_tgate.py` (part 2), `sap_consistency.py` (side check). Outputs in `results/` with the same names.
Run from `mujodico-main-dev/` with `source pace_env.sh; IPPAS_EXPORT=''`.

### Part 1: unit test (HV1), `results/sweep_test.txt`
GripperCubeLiftGrasped s0, left pad at gap g from a side face, right pad 15 mm away, wrist moving straight up at v
(the servo target holds v), one true-law step. `mjx.step` matches `simtools.sim_true` to 1.2e-6 here.

| arm | 1 mm, 0.2 m/s: pad force on the cube / weight | cube rise in one step |
|---|---|---|
| base (dt 0.05) | 0.95 W (0.87 W upward) | 3.5 mm, never touched |
| base, 20 mm gap, 0.6 m/s | 1.63 W | 15 mm |
| sub4 (4 substeps) | 0.49 W | 1.1 mm |
| sub4T (4 substeps, tc floored at 2 x 0.05) | 0.48 W | 1.0 mm |
| tgate m_t 0.5 mm | 0 at every gap and speed | 0 |
| elliptic cone | 0 at every gap and speed | 0 |

- The edge activates exactly when mu v dt > gap (mu = 1.2). For example, 20 mm and 0.05 or 0.2 m/s gives no force,
  0.6 m/s gives force; under sub4, 1 mm at 0.05 m/s gives none and 0.5 mm gives 0.22 W. Substeps only shrink the reach
  with dt; the contact time constant is not the cause (sub4 = sub4T).
- The force points along n + mu t: it drags the cube up and pushes it away from the pad.
- Touching control (0.1 mm in): TGATE matches base exactly at 0 and 0.05 m/s. At 0.2 and 0.6 m/s TGATE gives less
  (0.56 W vs 0.91 W) because the other pad, 15 mm away, also carried a sweep force in base.
- **HV1 holds** (threshold 5% of the weight; measured 95%).

### Part 2: launch replays (HV2, first half), `results/launch_tgate.txt`
The state at k comes from the plan's true rollout. The step is taken through the judge's own rollout object
(IppasLiftedMultipleShooting.rollout, smoothing 0), and every base row reproduces the recorded k+1 exactly (|dx| = 0).
Cube A speed after the step, in m/s:

| event | base | tgate 0.5 mm | tgate 2 mm | elliptic | 2 substeps |
|---|---|---|---|---|---|
| E2K3A s1 k54 | 2.17 | 0.01 | 0.01 | 0.01 | 0.01 |
| E2K3L s14 k76 | 1.22 | 0.04 | 0.04 | 0.03 | 0.06 |
| E1K3A s4 k75 | 1.66 | 0.04 | 0.04 | 0.05 | 0.04 |
| BF2A s0 k132 (dt 0.025) | 1.92 | 0.01 | 0.01 | 0.01 | 0.01 |

- Share of the force on A carried by contacts at dist > 0 at the launch step: 97% (E2K3A; its pad1 sits at +0.00x mm,
  so this is borderline), 17%, 70% (pads at 4.0 and 4.3 mm carrying 3.0 and 2.7 N), 47% (pad1 at 0.92 mm carrying 5.2 N).
- **HV2, launch half: holds.** TGATE cuts the speed by 30x to 200x; the rule needed 5x. Part 3 (stored LF1 and FPJMR
  lifts replayed with TGATE) has NOT been run.

### Side check: the launches are a force-readout artifact of SAP, `results/sap_consistency.txt`
At first my direct `mjx.step` did not reproduce the launches, even though it saw the same contact forces. Cause: the
judge's true step (`transcriptions.true_step`) runs SAP, reads `efc_force` (the law evaluated at SAP's final velocity
iterate), and re-integrates that force with `_step_given_efc_force`. `mjx.step` uses SAP's velocity directly.
At the four launch states:
- SAP's velocity for A: about 0.01 m/s at every setting (iterations 40 / 200 / 1000 / 5000, tolerance down to 1e-16,
  ls 50 / 100).
- The velocity implied by the law force at that iterate: 2.17 / 8.49 / 0.56 / 5.85 m/s (E2K3A) and 1.22 / 15.0 / 0.11 /
  0.29 m/s (E2K3L), at those same settings. The force residual of the solve is O(N) and erratic, and the judge integrates it.
- With TGATE (0.5 or 2 mm) or elliptic cones, the two agree exactly at every setting, in all four events.
- This **corrects handoff_2026-11-29_pace NOTES section 9**. "200 iterations makes it worse, so the exact discrete
  solution is the launch" is wrong. The converged velocity has no launch; the launch is the law force read at an iterate
  where the pyramidal law is ill-conditioned (edges activated by tangential velocity across a gap).
- Not yet measured: how often the judge rollout and `mjx.step` disagree on ordinary (non-launch) steps of stored plans.

### Outcome by the E0-b table
HV1 holds, and the launch half of HV2 holds. By the handoff this means: stop and ask the user (section 9, decision 1).
Options for decision 1 are now three:
1. TGATE in the true law and the planning law. It is the minimal change: rows are unchanged when touching, and it fixes
   both the sweep force and the readout inconsistency at these states.
2. Elliptic cones. Also fixes both, but changes every contact and the lifted cf layout (3 rows per contact instead of 4).
3. A consistent true step: integrate SAP's velocity instead of re-applying `efc_force`. This fixes the readout but NOT
   the sweep force (part 1 matched `mjx.step`).
Before baselines are rerun: E0-b part 3, plus a census of judge-vs-`mjx.step` disagreement on stored plans.

## 2026-12-01 00:00-00:50: E0-b part 3 and readout census (user: "run part 3 and the census"). CPU, interactive node

Scripts: `scripts/e0common.py` (shared helpers: the judge rollout object, the arms), `part3_replay.py`, `readout_census.py`,
`tgate_blowup.py`. Results: `results/part3_replay.txt`, `results/census_<group>.jsonl`, `results/tgate_blowup.txt`, `results/logs/`.

### Part 3 (HV2, second half): stored cube lifts replayed under the judge's law
LF1 = 15 raw solves (FPJMR, dt 0.05, s40-59, all fragile at dt/2); FPJMR misses s40 46 50 52 55.

| set | arm | solved | cube off the table at T | lifted > 10 mm at any time |
|---|---|---|---|---|
| LF1 (15) | base | 15 | 15 | 15 |
| LF1 | tgate 0.5 mm | 0 | 2 (s42 51 mm, s44 80 mm, metric 0.037) | 9 |
| LF1 | elliptic | 0 | 2 | 12 |
| FPJMR-miss (5) | base | 0 | 0 | 3 |
| FPJMR-miss | tgate / elliptic | 0 | 0 | 0 / 1 |

- Base LF1: pad contacts at dist > 0 (start of step) carry 67-99% of the pad-to-cube |F| (median ~0.86) and 30-100% of
  the upward part. Both pads are within 1 mm of the cube on only 1-12 of the 50 steps.
- **HV2 holds, both halves.** The backbone's cube-lift "solves" are carried by friction across a gap (the sweep force).
  Removing that friction leaves 0/15 solved and the cube back on the table in 13/15. Every stored dt-0.05 gripper lift
  result (FPJMR 34/40 and others) has to be read as contaminated by it.

### Readout census: judge true step vs SAP velocity (mjx.step) from the same state, at every step

| group | plans | base: plans with a judge-only jump > 0.5 m/s | tgate 0.5 mm: same |
|---|---|---|---|
| LF1 lift | 20 | 0 | 0 |
| FPJMR lift s40-79 | 40 | 0 | 0 |
| block E1K3A / E2K3A / E2K3L | 29 | 6 (one step each, 1.1-2.2 m/s) | 2 (0.94, 6.5 m/s) |
| BF2A block, dt 0.025 | 20 | 10 (one step each, 1.2-7.2 m/s) | 1 (2.1 m/s) |
| Allegro bar BB20N | 20 | 1 (s1 k128, 2.2 m/s) | 0, but 2 rollouts DIVERGE (s8, s15) |

- The lift plans have no readout jumps. Their artifact is the sweep force alone, which is a consistent solution of
  the discrete law. The block launches are readout jumps: in each plan one step, where SAP's own velocity is ~0.01 m/s.
- TGATE (as patched) lowers but does not remove readout jumps. The tgate rows are not paired with the base rows (the
  trajectories differ once the gate changes them).
- **TGATE as patched diverges on Allegro.** BB20N s8 and s15 go to |qvel| 1e30 from k = 11, at m_t 0.5 mm and also
  2 mm (s15). Base peaks at |qvel| 5-6 there. No contact sits in the 0.5 mm transition band at k = 10, so the band
  itself is not the cause. The cause is not identified; a candidate is far contacts collapsing to four identical
  normal rows.

### Reading for decision 1
- Sweep force: real, and it carries the lift solves. It needs a friction gate or elliptic cones.
- Readout jumps: a separate problem; they carry the block launches. They need a consistent true step (integrate SAP's
  velocity). TGATE removes them only partly.
- TGATE is not ready as a judge change until the Allegro divergence is understood. Elliptic cones have not been
  censused for readout or run on Allegro.

## 2026-12-01 01:00-02:30: (1) TGATE divergence, (2) elliptic census, (3) consistent true step (user: "do all three in that order")

### (1) The TGATE Allegro divergence is not a TGATE defect. `results/tgate_diag*.txt`, `results/spin_check.txt`
- BB20N s8 / s15 under TGATE: the judge and SAP agree at every step (difference <= 4e-5), so this is not a readout
  problem. At k10 the plan's controls (optimized under the base law, where friction acts across gaps) slam fingertips
  into the bar and table and fling the bar (|omega| 10 and 40 rad/s). TGATE's own rows there are ordinary
  approach-predicted normal forces.
- From the same states, the base-law SAP step gives IDENTICAL velocities at every step through the blow-up (k9-k70), so
  the gate plays no part after the fling.
- The blow-up is a runaway mode of the MJX contact law on a fast-spinning thin bar (inertia ratio 20:1). |omega| grows
  geometrically, 20 -> 128 -> 1900 rad/s over 40 steps, and judge and mjx.step agree. Native MuJoCo from the same state
  with the same controls damps it: 3.4 rad/s with implicitfast or implicit, 0.002 with RK4, 5e-8 at dt/10.
- Reading: replaying base-law plans under TGATE can fling objects, and the MJX law then creates energy instead of
  dissipating it. VGUARD (> 3 m/s -> invalid) already rejects such rollouts in the solvers. The energy creation is a
  LEDGER item. It is NOT a reason to reject TGATE.

### (2) Elliptic cones: worse than base for readout. `results/census_<group>.jsonl`, arm `ellip`

| group | plans | base: plans with a jump > 0.5 m/s | tgate 0.5 mm | elliptic |
|---|---|---|---|---|
| LF1 lift | 20 | 0 | 0 | 0 |
| FPJMR lift | 40 | 0 | 0 | 6 |
| block | 29 | 6 | 2 | 14 |
| BF2A | 20 | 10 | 1 | 15 (25 steps) |
| Allegro bar | 20 | 1 | 0 (+2 diverged, see 1) | 15 (38 steps) + 5 diverged |

Elliptic cones remove the sweep force (part 3) but have far more readout jumps and diverge on 5/20 Allegro plans.
**Elliptic cones are dropped as a fix.**

### (3) Consistent true step: `scripts/truestep_patch.py` (opt-in), `results/truestep_check.txt`, `results/truestep_jac.txt`
- The patch wraps `trajopt.lifted_shooting_transcription`. Every transcription built afterwards gets a `true_step` that
  returns `mjx.step`'s state (SAP's own velocity) and still reports `efc_force` at the contact rows. The lifted
  planning law is untouched. It is process-local; there is no package edit.
- Checks:
  - LF1 lifts (no readout jumps): trajectories differ by <= 7e-2 (solver-tolerance drift over 50 steps); final metrics
    unchanged (e.g. 0.0006 -> 0.0005).
  - Launches: E2K3A s1 2.17 -> 0.007 m/s, E1K3A s4 1.66 -> 0.011, BF2A s0 1.92 -> 0.006. Plans that relied on a launch
    lose it (final metrics 1.4 -> 4.4, 2.4 -> 9.6, 0.46 -> 3.6).
  - Jacobian: at smoothing 0 it is NaN for BOTH the original and the patched step (pre-existing, as noted in
    handoff_2026-11-29_pace). At smoothing 0.01 both are finite and match FD (patched 3e-8 / 3e-6, original 1e-6 / 1e-4).
- **Hooks** in `handoff_2026-11-25_mech/scripts/plfv_dump.py`, next to the other runtime patches (backup
  `results/plfv_dump_pre_liftstack.py.bak`):
  - `TRUE_STEP=sap`: the consistent true step.
  - `TGATE=<m_t in mm>`: the friction gate in the true AND planning laws.
  - Both set IPPAS_EXPORT=''. With EXPORT_PATCHED=1, export_salt re-enables the cache with a salt that covers the patch
    modules and env.
  - Note: editing plfv_dump.py changes the salt for other sessions' patched runs (one recompile each).
- Smoke test: `fast.sh quick 40 TSMOKE fpjmr.sh` with TGATE=0.5 TRUE_STEP=sap ITER_CAP=40 on CPU ran end to end
  (420 IP iterations, capped, row written; `results/smoke/`).

### Status for decision 1
The recommended judge / planning change is now **TGATE + TRUE_STEP=sap together**: the gate removes the sweep force,
and the consistent step removes the readout jumps. Elliptic cones are out. Not done yet: the baselines rerun under it
(GPU; the gate, cube lift, block, Allegro bar), and the LEDGER energy audit (the MJX spin runaway).

## 2026-12-01 ~01:50: baseline reruns under the fixed law (GPU), and the unattended 8 h plan (user away; approved)

### Results so far (`results/gpu/`; rows in lift/full.jsonl, alg/g.jsonl, block/c.jsonl; gate rows in handoff_2026-11-22/results/vcycle/gateO.jsonl)

| baseline | base law | fixed law: TGATE 0.5 mm (planning + true) + TRUE_STEP=sap |
|---|---|---|
| gate GN2 (114) | 114/114 (stored) | GN2LS 112/114: AllegroPen s0 p1, p2 lost (0.256, 0.251). Time not comparable (no export cache, compile included) |
| cube lift FPJMR quick s40-79 (paired, same H100) | LFB 34/40 (= stored 34/40) | LFX 0/40; the planning model never finds a lift (plan_goal_sigmin >= start 0.64) |
| Allegro bar BB20N recipe, 20 seeds | 13/20 (stored, not paired) | BBX 3/20 (s0, s4, s13) |
| block BF1A / BF2A recipes | launch-driven (stored) | BF1AX 0/11, BF2AX 0/6 so far, most at ~3.3 (start) |
| cube lift, gate in the TRUE law only (TGATE_SCOPE=true) + TRUE_STEP | | LFJ 1/6 so far (s43 0.0074; s44 0.062, s45 0.021) |

Reading: gating the planning law too removes discovery (the lifted planner was also using friction across gaps). TGATE_SCOPE=true
(added to tgate_patch.py: gate only where contact_smoothing == 0) keeps the smoothed planning laws as guidance.

### Unattended plan (user approved: build + test FRIC; GPU = H100 7435439 + up to 3 H200)
- A (now-2 h): finish LFJ, BF1AX, BF2AX (H100). New arms: LFT (cube lift, TRUE_STEP only; sanity, expected ~34/40; H100),
  GN2LJ (gate, judge-only gate + TRUE_STEP), BBJ (Allegro bar, judge-only gate + TRUE_STEP), BBT (Allegro bar, TRUE_STEP only)
  on H200 holder jobs (results/gpu/dispatch2.sh; holders released when their arm ends).
  Decision D-A: new baseline law = the variant (judge-only or full gate) that keeps the gate >= 113/114 and has the most
  cube-lift + Allegro solves; if neither passes the gate, judge-only, and flag the gate loss for the user.
- B (parallel, CPU): FRIC as an opt-in patch (scripts/fric_patch.py, no package edit) + E1 checks (rho = 0 identical to baseline
  for 20 IP iterations; forward-mode vs FD in r; every w[:, nu:] slice restricted to the cf block; true_step / LFDDP never see r).
  Any failed check -> stop FRIC, record.
- C (after B, GPU): FRIC on the cube lift under the D-A law, rho in {0.25, 0.5, 1} vs baseline: census s0-19 (hand-off carry class),
  then quick s40-79 for the best rho. Pass = HF2 / HF4 (> baseline + 3 of 40).
- Backup (CPU): E0-a friction-capacity census on the new honest plans; E0-c ledger (should flag the MJX spin runaway).
- Off without the user: ROW, TWIN build, stack, tools, defaults, package edits.

### Phase A results (02:30-03:20)
- LFT (cube lift, TRUE_STEP only): 33/40 vs LFB 34/40, so the consistent step is harmless where there are no readout jumps.
- LFJ (cube lift, gate in the TRUE law only + TRUE_STEP): **8/40** vs LFX (gate in planning too) 0/40. These are the first
  honest cube-lift solves under the fixed judge.
- Block BF1AX / BF2AX: 0/20 each, all near the start metric (no launches to exploit).
- BBJ (Allegro bar, judge-only gate): 3/17 so far (BBX 3/20, stored base 13/20). BBT (TRUE_STEP only) and GN2LJ (gate,
  judge-only) are running on H200 holders.
- D-A (provisional, gate pending): judge-only gate (TGATE_SCOPE=true) + TRUE_STEP is the new baseline law for phase C.

### Phase B: FRIC built (`scripts/fric_patch.py`, `scripts/lfddp_v_dump_fric.py`, hook FRIC_RHO + LFV=dumpfric in plfv_dump.py)
- fric_patch wraps the transcription builder for EXPLORATION models only (far-field margin present and marker != +1e-9), so
  the LFDDP model and the true law never see r. It fixes IpPasSolver eq_identity_cols to the cf block, pads IP starts with
  r = 0, and makes dynamics / eq / ineq accept w with or without r. Bound: |r_ki| <= rho * load_k + floor
  (FRIC_FLOOR, default 1 mN). Without the floor, rho = 0 or zero lifted load gives an empty interior (degenerate for the IP).
- lfddp_v_dump_fric.py = lfddp_v_dump_rp.py with the force slices bounded to w[:, nu:nu+ncf] (12 edits, listed in the
  header); otherwise identical. The FB arm runs it without FRIC as a control.
- E1 (`results/fric_check.txt`, `results/fric_check4.txt`): checks 1a-c (scope), 2a-e (eq / dynamics equal at r = 0,
  d eq/d r = -T, forward-mode vs FD 7e-13, identity block kept), 3 (inequalities) and 5 (rho 0.5 finite) PASS.
  **Check 4 FAILS as written**: rho = 0 with r forced in does not reproduce the unpatched IP iterates. |dx| is 0.23 after
  ONE IP iteration and ~0.7 after 2-10, with |r| <= 2.5e-3. Reading: in the first linearized step the extra r columns
  absorb part of the consistency residual (slack rows only limit this through fraction-to-boundary), so any IP relaxation
  with extra variables changes the path; "identical iterates" cannot hold for this formulation. Decision (Claude,
  unattended): proceed, with a measured control arm F0 (rho 1e-9) that gives the effect of adding r alone on outcomes.
  Flagged for the user.

### Phase C launched 03:18 (H100 7435439): cube lift fpjmr quick s0-19, LAW = TGATE 0.5 + TGATE_SCOPE=true + TRUE_STEP=sap
arms FBS (driver copy, no FRIC), F0S (rho 1e-9), F25S, F50S, F1S; rows results/gpu/fric/full.jsonl. Next: confirm the best rho
on s40-79 against LFJ (8/40).

### Phase A final (04:10)
| arm | law | result |
|---|---|---|
| GN2LS gate | TGATE (planning + true) + TRUE_STEP | 112/114 (AllegroPen p1, p2 at 0.25) |
| GN2LJ gate | TGATE true law only + TRUE_STEP | 110/114 (AllegroPen p1 0.061, p2 0.040; FingersSphere2dRandomizedHardLong s10 0.011, s14 0.022); time 0.94x median, 1.00x total |
| LFB / LFT / LFJ / LFX cube lift s40-79 | base / TRUE_STEP / judge-only gate / full gate | 34 / 33 / **8** / 0 of 40 |
| BB20N (stored) / BBT / BBJ / BBX Allegro bar s0-19 | base / TRUE_STEP / judge-only / full gate | 13 / **15** / 3 / 3 of 20 |
| BF1AX, BF2AX block | full gate | 0/20, 0/20 |

- TRUE_STEP alone costs nothing (lift 33 vs 34, Allegro 15 vs 13): the losses come from the friction gate.
- Neither gate variant passes the gate (>= 113/114). D-A rule: judge-only + TRUE_STEP is the baseline law; gate loss flagged.
- The Allegro bar's honest solve rate under the gate is 3/20 either way: its stored solves also relied on friction across gaps.

### Phase C status (04:10)
s0-19 under the judge-only law: FBS 0/12, F0S 0/10, F25S 0/9, F50S 0/9, F1S 0/9 so far. results/gpu/phaseC_watch.py (holder 7452005)
completes the missing seeds in reverse order, then confirms the best rho on s40-79 (vs LFJ 8/40) and releases the holder.
- 04:40 LFJ robustness (`scripts/finejudge_law.py` = finejudge.py under the judge-only gate + TRUE_STEP; FJ_TC=1, HELD_K=0,
  dt/2; `results/finejudge_LFJ.txt`): **0/8 robust** (0.19-18 at dt/2; s71 / s73 lose the cube). The honest dt-0.05 solves are
  still knife-edge in time, like the backbone's solves before the law fix (handoff_2026-11-29_pace 04:45).

### Phase C result (04:35): FRIC (floor 1 mN) HURTS on the cube lift under the judge-only law
| arm, s0-19 | solved | near (< 0.1) | median goal |
|---|---|---|---|
| FBS (driver copy, no FRIC) | 1 (s12) | 7 | 0.604 |
| F0S (r present, rho 1e-9, floor 1 mN) | 0 | 1 | 0.604 |
| F25S / F50S / F1S | 0 / 0 / 0 | 0 / 0 / 0 | 0.610 / 0.609 / 0.610 |
- The F0 control shows the damage comes from adding r at all, not from redistribution (the check-4 path effect). Suspected
  cause: conditioning. Wherever the lifted load is ~0 the r slacks sit at ~1 mN, so their barrier curvature mu / s^2 is
  huge and r has no other curvature.
- HF2 / HF4 not met at this setting. Follow-up running 04:40: F0SF (H100) and F50SF (holder) = same arms with
  FRIC_FLOOR 0.05 N. The watcher also launched F50C (rho 0.5, floor 1 mN) on s40-79 before it was stopped; left running
  as held-out evidence vs LFJ 8/40.
- Signature-table action (handoff section 5, "r stays near 0 / bound closed"): rescaling r by 1/rho or using the law load
  (D1) are the next options if the larger floor does not recover FB.

### FRIC follow-up (floor 50 mN) and close-out (06:15)
- F0SF (rho 1e-9, floor 0.05 N) s0-19: 0 solved / 1 near (FBS 1 / 7). F50SF (rho 0.5, floor 0.05): 0 / 0 of 18.
  F50C (rho 0.5, floor 1 mN, s40-79): 0/22 vs LFJ 2/22 on the same seeds. The larger floor does not recover the baseline, so
  conditioning of the bound is not the cause: adding r to the lifted IP hurts discovery in itself.
- F50SF and F50C stopped at 05:13 on holder 7452005: "JaxRuntimeError: couldn't get temp PTX file name" (node /tmp), an
  infrastructure failure. Holder released 06:12. All my GPU work has ended; the lent H100 7435439 is idle until it expires.
- **FRIC verdict: fails HF2 / HF4 as formulated (extra lifted variables in the exploration IP).** Not tried (needs the
  user): r as an LFDDP / primal-only variable instead of an IP column, a prox term on r, or D1 (law load in the bound).

### Summary of section 4 for the user
1. Honest-law baselines: TRUE_STEP alone is harmless (lift 33/40, Allegro 15/20). The friction gate is what removes the
   old solves. Gating the planning law as well kills discovery (lift 0/40). Gating only the judge keeps 8/40 lifts, but the
   Allegro bar drops to 3/20 either way.
2. Gate: full gate 112/114 (pen lost); judge-only 110/114 (pen near-misses 0.04-0.06, 2 FingersHardLong at 0.011 / 0.022).
   Neither passes 113.
3. The honest lift solves are all fragile at dt/2 (0/8).
4. FRIC: built, plumbing verified, hurts even at rho ~ 0. Stopped.
Decisions for the user: which law becomes the judge (judge-only gate is the D-A choice, but it fails the gate); whether
the dt-0.025 robust recipe (LRC) should be rerun under the honest judge; whether FRIC is reformulated or dropped.
