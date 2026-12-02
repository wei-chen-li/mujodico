# Handoff: Allegro grasp stability, solve rate, harder tasks (2026-11-30, 09:00-15:30)

Continues `handoff_2026-11-30_allegro/HANDOFF.md` (dt-0.02 recipe; pose-robust bar lift / push 10/20).  The full timestamped log is
`NOTES.md` in this folder.  Shared code stays in `handoff_2026-11-30_allegro/scripts` (clean_tasks.py, tool_fast.sh, alg_recipe.sh,
robust_table.py); new scripts and all results are here.

Terms:
- **solve** = held task metric < 0.01 in the planning model (dt 0.02 unless stated).
- **pose-robust** = the plan replayed open-loop at dt/2 still holds the goal pose.
- **rest-robust** = the dt/2 replay also comes to rest (object at-rest velocities included).

All rows: ABRFS recipe + VGUARD, quick lane, GPU.  0 rows were rejected by VGUARD this session.

## 1. Bottom line

1. **Stable grasps: partly solved for lift, task-dependent elsewhere.**
   - HOLD_K=10 (goal held over the last 10 stages instead of 5) makes bar lifts come to rest at dt/2.  The end-of-plan vibration was
     residual settling, not contact damping (tested directly).
   - The same change hurts discovery on push / tools / pen.  The working form is two-stage: discover with K5, then a **stabilize
     polish** (restart from the K5 solve with K10 + `JUDGE_FINE=2 JUDGE_FINE_ROBOT=0`).
2. **Solve rate: no new gain.**  Coarse-to-fine (dt 0.04 -> 0.02) is fast on the bar lift but is not better, and is worse on tools.
3. **Harder tasks: still essentially unsolved.**
   - The pen with the pen held is 2/20 (genuine).
   - Shelf, hammer, screwdriver turn, brush sweep, eraser wipe and spatula flip are 0.
   - The earlier spatula-flip "progress" was all physics exploits (section 4).
4. **Framework + step-doubling test (user request, section 5).**
   - The per-step coarse-vs-refined disagreement localises exploits precisely (with contact stiffness pinned).
   - It does not predict robustness.
   - Refining dt in this contact law also stiffens contact (~4x), so refinement should be split into time and stiffness.

## 2. Results

| task | arm | seeds | solves | pose-robust | rest-robust |
|---|---|---|---|---|---|
| bar lift `AllegroBBarLift20H` | K5 (prev. session, BB20N) + pose polish | 20 | 13 | **10** | 0 |
| | **K10 from scratch** (BB20K10) | 20 | 13 | 4 | **4** (s3, 4, 6, 8) |
| | **K5 -> K10 stabilize polish** (K5K10L, from the 12 non-rest-robust BB20N plans) | 12 | | | **3** (s4, 12, 18) |
| | either route | 20 | | | **6** (s3, 4, 6, 8, 12, 18) |
| | coarse-to-fine (C2F: dt-0.04 plans x2 as warm start, K10) | 20 | 11 | 3 of 12 | 1 of 12 |
| | rest polish from K10 plans (BB20K10RR) | 7 | 0 | | 0 (best 0.027) |
| bar push `AllegroBBarPush20H` | K5 (BBP20N) + pose polish | 20 | 14 | **10** | 0 |
| | K10 from scratch (BBP20K10) | 20 | 10 | 1 | 1 |
| | **K5 -> K10 stabilize polish** (K5K10P) | 14 | | | **4** (s2, 13, 18, 19; s4, 8, 10 at 0.02-0.03) |
| | C2F | 4 | 0 | | |
| screwdriver lift | K5 + pose polish (SDL20N/SDL20RF) | 10 | 4 | **5** | |
| | K10 from scratch | 4 | 0 (K5 solved 3 of them) | | |
| | K5 -> K10 stabilize polish | 4 | | | 1 (s3) |
| | C2F | 10 | 3 | | |
| spatula lift | K5 + pose polish | 10 | 5 | 3 | |
| | K10 from scratch | 10 | 5 (s1 new) | | |
| | C2F | 10 | 2 | | |
| brush lift | K10 | 10 | 1 (= K5) | | |
| **pen, pen held throughout** `AllegroPenBoardT20H` | K5 | 20 | **2** (s4, s8: pen held ~290/300 steps, pins pressed 11-12 of 12 mm) | 0 | |
| | K10 | 7 | 0 | | |
| eraser wipe, eraser held | K5 | 4 | 0 (all stall at 0.206) | | |
| brush sweep, brush held | K5 (prev.) | 6 | 0 | | |
| hammer / screwdriver turn, held | K5 | 2 / 4 | 0 (do-nothing / 0.73-2.7); killed | | |
| bar onto shelf (low, far) | K5 / K10 | 1 / 2 | 0: push basin (bar shoved into the shelf face) | | |
| bar onto tall close shelf | K10 | 5 | 0: grasps + lifts + carries, stalls just below the shelf top | | |
| spatula flip, solid toast + VG_W 25 | K5 / K10 | 4 / 4 | 0 (1.0-1.7, ~start cost) | | |

## 3. Findings

- **The end-of-plan vibration is settling, not damping.**  Contact solref dampratio 3 / 10 does not reduce the dt/2 at-rest velocities
  and breaks plans.  A longer held window (K10) makes the plan settle earlier: bar lift rest-robust 0/10 -> 4/10 (s0-9).
- **K10 hurts discovery of harder grasps.**
  - push pose-robust 1/20 vs 7/20;
  - screwdriver 0/4 on K5-solved seeds;
  - pen 0/7.

  Hence the two-stage stabilize polish.  It converts about 1 in 4 non-rest-robust solves (lift 3/12, push 4/14, screwdriver 1/4).
- **Coarse-to-fine inherits the coarse plan's ending.**  Some lift seeds solve in seconds, but the plans are less rest-robust, and tool
  lifts are worse than solving from scratch (C2F 2-3/10 vs 4-5/10).
- **Harder-task failures are discovery failures**, consistent with the cube-stack thread:
  - push basin (low shelf);
  - go-over-the-obstacle local minimum (tall shelf);
  - do-nothing when the task cost has no gradient until the tool contacts the target (hammer, screwdriver turn);
  - long strokes (brush sweep);
  - a common stall (eraser 0.206 on all seeds, not diagnosed).

## 4. Physics exploits found and closed

- **Hollow toast.**  The toast touched the table only through 3 mid-plane spheres, so the old spatula flips pivoted it through the table
  (SPT20N s0 / s1 / s2 sink 28 / 38 / 23 mm).
- **Post-compile contype edits are silently ignored.**  The first "SolidToast" (editing `model.geom_contype` after compile) gave no
  MuJoCo or true-law contact.  Fixed by adding the slab to `table_contacts.ADD` while the base compiles: `AllegroSpatulaFlipSS*` in
  clean_tasks.py (tilted toast drops: old 38-41 mm sink, SS 0 mm).
- **The solid slab opened a new exploit.**
  - Mechanism: the blade pushes the toast's edge sphere `toast_l` while the slab rests on the table (a pivot).  In ONE 0.02 s step the
    toast goes from rest to 44-51 rad/s and a corner sinks 25 mm.
  - Evidence: without the blade-toast_l contact, 0.02 rad/s.  At dt/4 the same commands do nothing.
  - Linear speed stays < 1 m/s, so the VGUARD speed cap misses it.
  - Closed by **`VG_W`** (new, opt-in, in `lfddp_v_dump_rs.py`): a cap on free-body angular speed.  Unset = unchanged, including the
    export key.
- **Screens for every new task** (`scripts/sink_screen.py`): deepest visible solid point below the table + peak |w| + 1-step spin-up.
  - All 188 solves / near misses of both sessions peak at |w| <= 13.8 rad/s.
  - `VG_W=25` rejects none of them; recommended alongside `VGUARD=1`.
  - Only the pre-backstop bar (old AllegroBarLiftH) sinks.

## 5. Framework and the step-doubling test

Today's changes fit three questions about an approximate model that the optimizer will exploit:
1. **Specification**: does the objective ask for the intended outcome?  Held-tool end condition, tool-only targets, held goal window.
   The principled form of the held window is a terminal-equilibrium condition; K5 / K10 are finite-window proxies, hence task-dependent.
2. **Model validity**: is the plan inside the region where the model is trusted?  VGUARD, VG_W, sink screen, solid geometry.
   Thresholds are ad hoc.
3. **Consistency under refinement**: does the solution persist as the discretisation is refined?  dt 0.02, dt/2 replay, polish
   (= one mesh-refinement step with warm start), C2F.

Discovery (shelf, tool use) is a fourth, separate problem: search, handled by the backbone's continuation.

**Step-doubling test** (`scripts/step_doubling.py`, `scripts/sd_analyse.py`; results in `results/sd*` and `results/cert`):
- **Method.**  At every visited state of a stored plan, compare one dt step with two dt/2 steps under the same command.  197 plans,
  138 coarse solves.
- **The refined model stiffens contact.**  REFSAFE clamps the contact time constant to 2 dt, so dt/2 = ~4x stiffer.  The stiffer model
  kicks light bodies resting at a contact (spatula 186 rad/s, bar 24 rad/s).  With tc pinned (`PIN_TC=1`) the same steps agree to
  0.1 rad/s.  Refinement should change dt only, and treat stiffness as a separate axis.
- **Exploit localisation works.**  On the solid-toast model, pinned step doubling flags exactly the blow-up step (coarse 51 vs fine
  0.02 rad/s) and nothing before it.  Use it directionally: flag steps where the COARSE step kicks.
- **Robustness prediction does not.**  AUC for non-pose-robust vs pose-robust solves is 0.60-0.69 (pinned or not); hold-phase errors vs
  rest-robust ~0.8 on 12 positives.  Robustness is a global property (how the grasp amplifies small errors); keep the full dt/2 replay
  as the certificate.
- **The certifier can blow up.**  The refined (dt/2) stepper itself blows up from some ordinary states (33-413 rad/s, even with tc
  pinned).  In the dt/2 replays: 11 of the 83 non-pose-robust verdicts involve a refined-model blow-up, 0 of the 55 robust.  Counting
  them as unknown moves pose-robust 40% -> 43%, so most non-robust verdicts are genuine grasp losses.  Add a spin cap to the certifying
  replay.

## 6. Recommended recipe (all opt-in; scripts in handoff_2026-11-30_allegro/scripts)

1. **Discover**: `HOLD_K=5 HELD_SEL=5 alg_recipe.sh` at dt 0.02, with `VGUARD=1 VG_W=25`.
2. **Certify**: dt/2 replay (`robust_table.py`, POS_ONLY / OBJ_ONLY), with a spin check on the replay.  Screen with `sink_screen.py`.
3. **Polish** solves that are not pose-robust: `JUDGE_FINE=2 JUDGE_FINE_POSE=1 FROM_US=<plans>`.
4. **Stabilize** solves that are not rest-robust: `HOLD_K=10 JUDGE_FINE=2 JUDGE_FINE_ROBOT=0 FROM_US=<plans>`.  For lift-only tasks,
   K10 from scratch is equally good.
5. Never put the fine judge or K10 into the first search of tool / push / use tasks.

## 7. Next steps

1. **Split refinement.**  Certify at dt/2 with the contact time constant pinned (pure time refinement), and test contact stiffness
   separately.  Re-score the stored plans both ways.
2. **Replace the window hold** with a terminal-equilibrium condition (final state a fixed point under the final command); compare with
   K5 / K10 on push and screwdriver.
3. **Diagnose the common stalls** (eraser 0.206 on all seeds; pen 0.22 / 0.46 clusters) before any new task design.
4. **Shelf / use tasks** fail at discovery (push basin, obstacle go-around, no gradient before tool contact).  This is the same limit as
   the cube stack; it needs a solver-level change, not more task devices.
5. Gate check before any default changes (VG_W, PIN_TC certification).

## 8. Files

- New / changed code:
  - `handoff_2026-11-30_allegro/scripts/clean_tasks.py`: shelf tasks, dt-0.02 tool-lift and held-use variants, `AllegroSpatulaFlipSS*`.
  - `handoff_2026-11-25_mech/scripts/lfddp_v_dump_rs.py`: `VG_W`.  Backups in `results/*.bak*`.
- Scripts here:
  - `launch2.sh`, `hold_*.sbatch`;
  - `damp_test.py`, `sink_screen.py`;
  - `step_doubling.py` (`PIN_TC`, `EXTRA`), `sd_analyse.py`, `certifier_blowups.py`.
- Results: `results/gpu` (g.jsonl, plans, logs), `results/c2f`, `results/gifs`, `results/sd`, `results/sd_pin`, `results/cert`,
  `results/spin_screen.txt`.
- Gallery: https://claude.ai/artifact/SFT7XXuW2qW3hxAvoqRoMu.  The spatula-flip GIF is labelled as an exploit.
