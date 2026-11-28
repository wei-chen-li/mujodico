# Stack / Allegro failure diagnosis (2026-11-27, offline, CPU only, no solver runs)

Run from the repo root with `.venv/bin/python mujodico/docs/handoff_2026-11-27_diag/scripts/<script>`.
All three scripts only read stored plans/dumps (`handoff_2026-11-25_mech/results/{nx,al}`) and do true-law / MuJoCo kinematics.

## 1. Stack metric decomposition (`stack_decomp.py K2 KZ10 KPJMR`)
Per-term split of the success metric (matches the logged true metric to 3 decimals on every seed).

| state | A xy | A z | A yaw | B pos | total |
|---|---|---|---|---|---|
| start (s0-19 mean) | 5.50 (88%) | 0.25 (4%) | 0.51 (8%) | 0 | 6.26 |
| K2 push end (mean) | 0.22 | 0.25 | 0.05 | 0.04 | 0.56 |
| KZ10 end | 0.11 | 0.23 | 0.10 | 0.04 | 0.48 |
| KPJMR end | 0.08 | 0.23 | 0.04 | 0.05 | 0.40 |

- Pushing removes about 93% of the start cost with no grasp. It also delivers the yaw goal: A rotates +60 to +110 deg on
  the table. What remains is the full 5 cm of height (0.25), plus A pressed against B's side (xy about 30 mm) and B
  shoved (about 20 mm).
- Required A yaw change = 90 deg + (yb - ya): 46-113 deg over seeds 0-19 (the cube's 90-deg symmetry is not used by the cost).

## 2. Allegro thumb reach (`thumb_kin.py`, seed 0)
- With the wrist at the witness pinch pose, interpolating the thumb from its start joints to the witness grasp joints
  closes the thumb gap monotonically, from 15 mm to 0. The thumb's path has no detour.
- Offsetting the wrist from the pinch pose and minimising the thumb-bar gap over 3000 random thumb configurations gives
  14-17 mm at 40 mm (x or z) and 31-35 mm at 60 mm. At those offsets the thumb cannot reach the bar at all. A 20 mm offset
  still reaches, and y (along the bar) does not matter.

## 3. Where the first exploration leaves the wrist (`allegro_wrist.py`, ABa dumps, seeds 0-9)
Stage of closest wrist approach to the witness pinch pose (bar frame), at the last first-exploration iterate:
- Seeds 0, 1, 2, 5, 7: the wrist is 36-60 mm short in -x and 11-26 mm high. ff/mf/rf are at 0-6 mm on the bar's near side,
  the thumb is 51-123 mm away, and the thumb joints are at their start values. This is out of thumb reach (section 2).
  Advancing the wrist would push or roll the bar.
- Seeds 3, 4, 8: the wrist arrives within 5 mm, but the hand shape has drifted (thumb thj0/thj1 rotated). The thumb is
  11-64 mm off, and some fingertips penetrate the bar (lifted iterate).
- Seeds 6, 9: the wrist is 15-16 mm short and nothing touches (10-28 mm).

## 4. Correction: the z-heavy carry "grasp and lift" plans are last-step flicks (`carry_plans.py`, `carry_tail.py`, `stack_held*.py`)
HANDOFF_curvature_and_patience.md §14.5 said that CCZ10 / CCZ30 "grasp and lift 25-57 / 43-74 mm" in 7/9 and 6/8 seeds.
True-law rollouts of the stored plans (`results/dg/plans`) do not support that:
- In all 20 CCZ10 / CCZ30 plans, no step has both jaws within 3 mm of the capsule.
- A rests on the table until step 88 of 90. One jaw then strikes the rounded lower half (pad 12-38 mm below A's centre).
  A leaves at vz 0.7-0.9 m/s and vxy 1.1-1.4 m/s, and the horizon ends with A in flight. The "max lift" is at k = 90.
- Why it pays under Z10: terminal z weight 40 x 1000 = 40000. Removing 57 of the 80 mm gains about 235, and the
  terminal speed costs about 40 x 1.3^2 = 70. Under the true z weight the gain is only about 23, so C-0 (true weights)
  drops the flick and returns to the drag: z error 0.56-0.64 (all 8 cm missing), xy about 0.
- Stack "carries" are not grasps either:
  - KZ10 s17 is a flick at step 55. A tumbles 90 deg and ends leaning on B.
  - KPJMR s1 is a one-jaw shove at about 0.6 m/s over the last 15 steps; the other jaw is 20-28 mm away.
- The only real grasp-carry among them is CCZ10XYT s9: held 38 steps, near-solve 0.127. CCZ10XYT s0 (0.067) holds for
  9 steps, then tosses.
- Pattern: plans leave A untouched for the first 50-88 of 90 steps and act at the end.
- Lesson: classify plans by steps held while airborne (both jaws in contact), not by max lift. `an_stack.py` CARRY uses
  max lift.

## 5. Follow-up runs (items 1-5, started 2026-11-27 16:30; interim, see section 6 for the final summary)
Code: scripts/diag_tasks.py (clock / held goal 'H' variants, grasped starts, heavy-bar planning models), hold_patch.py,
deadend.py (+ check_deadend.py), classify.py, make_grasped.py (grasped_x0.npz), allegro_census.py, stack_end.py,
batch_rows.py; driver copy handoff_2026-11-25_mech/scripts/lfddp_v_dump_rs.py (LFV=dumprs, --resid-ex N);
plfv_dump.py imports diag_tasks and applies hold_patch for tasks with HOLD_K (backup results/plfv_dump_pre_diag.py.bak).
Runs: results/batch1 (shared pull queue, also feeds batch2 lines), results/batch2, results/allegro, results/allegro_full.
Interim findings:
- test_hold.py: all checks pass (H variant = base off the clock to 1e-10; cost identity without clock; held cost = old terminal cost).
- classify.py on stored plans: FPJMR lift solves 67/67 are SOLVED-TRANSIENT (metric < 0.01 at T only; holding the final
  command 5 more steps leaves the goal, median persist metric 1.4): the last commands chatter (wz target 0.07 <-> 0.24)
  and open the jaws, a free terminal-step artifact.  Stack K2/KZ10/KPJMR: PUSH 60/60.  CCZ10/30 carry: FLICK 16/20.
- Dead-end test: stack push finals 47/60 flagged; Z10/Z30 carry flicks 18/20; lift finals flag exactly the misses (11/80);
  gate GN2 mid-trajectory unsolved states 6/265 flagged (4 on one AllegroBallTableHard seed: rolling contacts are not
  modelled by translation-only candidate directions); at the FIRST-EXPLORATION HAND-OFF it does not predict the outcome
  (23/34 eventually solved lift runs flagged) -> use only on exhausted incumbents.
- Grasped starts (S2 recipe): carry 9/10 (+ held 5/5); stack 0/6 (+ held 0/8): low transport clips B's edge and shoves B
  (5/14), grasp lost en route (7/14), wrist yaw short of the needed 90-110 deg; held s5/s8 near-solves 0.021/0.024.
- Allegro census (first exploration, 10 seeds, true rollout of the iterate): wrist within 20 mm of the pinch pose
  AB0 0, ABH10 3, ABH100 5, ABH100+FFM0.05 8; thumb & finger both < 6 mm: 0 / 3 / 7 / 9.

## 6. Final results (2026-11-27 23:40; all allocations released).  Rows: results/rows_final.txt (scripts/batch_rows.py)
| item | arm | result |
|---|---|---|
| 1 held goal, lift s0-19 | FPJMR (stored) / FPJMRH | 16/20 / 10/20 at T; FPJMRH classes: HELD 1, PERSIST 2, TRANSIENT 7 |
| 3 grasped carry s0-9 | G2CarryG / G2CarryGH | 9/10 / 10/10 |
| 3 grasped stack s0-9 | G2StackG / G2StackGH | 2/10 / 1/10 |
| 4 Allegro full s0-9 | ABS (heavy x100 first 160 its) / ABSF5 (+FFM 0.05) | 1/10 / 1/10 (ABa 0/10, ABb 1/10) |
| 5 stack H s0-9 | KPJMRH / KPJMRHR | 0/10 / 0/10 (all PUSH) |
| 5 carry H s0-9 | CPJMRH / CPJMRHR | 0/10 / 0/10 |
| 5 lift H s0-19 | FPJMRH / FPJMRHR | 10/20 / 10/20 (resid fired on 4 misses, rescued s12; s7, s11 lost) |
| 5 premise: lift A 5 cm in place from the K2 push plan | RZW (warm) / RZC (cold) | 0/10 / 0/10; RZW ends at 0.249 = the full 5 cm, first exploration capped with no true-law response |
- Identity: LFV=dumprs without --resid-ex == dumprp bit for bit on the same node (ID_dumprp / ID_dumprs, results/ident);
  the same line on another node gave 0.0011 vs 0.0028 (IDRS): CPU runs are not reproducible across node types.
- Held goal: planning objective only; the driver still selects / stops on the metric at T, so plans that touch the goal at
  T win.  Next fix: read-outs and selection on the held metric (max over the last K+1 states) for H tasks.
- Residual exploration: on the held stack the model ladder collapses in ~5 LFDDP its, so the test runs on the crude
  first-exploration incumbent and picks yaw; where it fired on lift (z) it rescued 1 of 4.  The premise test shows the
  real obstacle: a full-horizon push plan leaves no time / no response for inserting a grasp.
