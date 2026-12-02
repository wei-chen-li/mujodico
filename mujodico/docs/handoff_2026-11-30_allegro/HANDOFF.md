# Handoff: Allegro grasping without physics hacks (autonomous session, 2026-11-30 01:30-09:30)

Request: a fast, general recipe that gets the Allegro grasp/tool tasks (or simpler versions with simpler geometry) working
reliably, with the physics-engine hacks and the unintended solutions engineered out, compatible with the PLF-V backbone.
The full timestamped log is NOTES.md in this folder.  This file is the short version.

## 1. Bottom line

1. **Fast lane works.**  GPU + all seeds in one process + export cache + `fast.sh quick` (HANDOFF_SPEED.md).  After the
   one-off compile (~20-25 min cold, H100 with 6-8 cores), an Allegro seed takes 10-200 s (median ~90 s).  A 10-seed arm is
   ~45 min end to end.
2. **Gross hacks removed.**
   - Tool ejections (30-160 m/s): rejected by the validity guard (`VGUARD=1`).
   - Bodies sinking through the table: fixed in the task model (backstop bar).
   - Hand pushing targets directly: impossible by construction (targets collide only with the tool).
   - Flicking / dropping the tool: excluded by the held-tool end condition (tool must end in the air, at rest).
   With these, the plans found are physically plausible at the planning resolution, and the push plans are the intended
   behaviour (bar grasped, carried, pushes the puck, held at the end).
3. **Reliability at the planning resolution (dt 0.04).**  Recipe = ABRFS bar recipe on the backstop bar / original tool
   lifts, plain search:
   - backstop bar lift: 17/30;
   - backstop bar push: 4/10 (+1 near);
   - original screwdriver lift: 5/10 (11-29: 1/5);
   - original spatula lift: 1/9.
   [final numbers: section 3]
4. **The central finding: none of these solves is robust to refining the time step.**  Replayed at dt/2, they lose the
   object (held task metric 0.03-36).  Scripted witnesses DO transfer across dt (0.04 -> 0.02 -> 0.01), so the tasks are
   sound and the optimizer's plans are marginal: least-effort grasps and command jumps that only work in the exact
   discrete model they were optimized in.
   Things that did NOT make them robust:
   - the fine judge inside the search (strict, LAM 0.5, larger cap): 0;
   - a polish restart under the fine judge: best 0.026;
   - planning at dt 0.02 (fails at 0.01);
   - TVLQR feedback.
   [grip margin: section 3]
   Honest status: "reliable at the planning model's resolution, not yet robust to model refinement".

## 2. What changed (all opt-in; defaults unchanged; backups in results/*.bak)

| file | change | switch |
|---|---|---|
| `handoff_2026-11-25_mech/scripts/lfddp_v_dump_rs.py` | **fine judge**: every true-law candidate is also rolled out open-loop at dt/n and keyed by coarse + LAM relu(fine - coarse) (LAM 1 = worse of the two) in true_eval / true_one / true_both (line search, cycles, LPEC acceptance) and the reported result; rows get `judge_fine`, `fine_goal` | `JUDGE_FINE=n`, `JUDGE_FINE_LAM`, `JUDGE_FINE_ROBOT=0` (fine key = held task metric without the robot-at-rest selection term) |
| same | `VGUARD` (11-29): free bodies must stay in a 0.5 m box and under 3 m/s; rows always report `valid` / `vg_viol` | `VGUARD=1` |
| `handoff_2026-11-25_mech/scripts/run_dump.sh` | `XLA_EXTRA` becomes `XLA_FLAGS` (the script unsets XLA_FLAGS) | `XLA_EXTRA=...` |
| `handoff_2026-11-24_pace/scripts/smooth_patch.py` | hinge on free-body ANGULAR speed | `SMOOTH_AW`, `SMOOTH_WMAX` |
| `handoff_2026-11-29_tools/scripts/tool_tasks.py` | imports `clean_tasks` (guarded: a failure only prints) | - |
| `scripts/clean_tasks.py` (new) | task family below + grip-margin planning models (`...Mu05`) + dt-0.02 variants | task names |

Task family (`clean_tasks.py`; the bar is the tool: capsule r 1.5 cm, 14 cm, 100 g):
- `AllegroBBarLift40H` (**backstop bar**): the old AllegroBarLift support (4 hidden spheres, now protruding 1 mm) **plus** the
  capsule colliding with the table, so a rotated bar can no longer sink.  Lift 8 cm, at rest.
- `AllegroBBarPush40H`: push a puck (4x4x6 cm box on x/y slides; only the bar can touch it) 8 cm, then hold the bar 5 cm up
  at rest.
- `AllegroCBar*`: the same with capsule-only table support.  Discovery collapses (2/10); kept for the record.
- `...20H`: dt 0.02 versions (horizon x2), including the original screwdriver / spatula / brush lifts (`AllegroScrewdriverLift20H`).
- `...Mu05`: planning models with all non-table friction x0.5 (grip margin; judge keeps the true friction).

Scripts (`scripts/`):
- `tool_fast.sh`: `fast.sh` wrapper = ABRRS line + the task's heavy ramp + VGUARD; `FEFF=1` -> ABRFS; `FROM_US=<pattern>` restarts.
- `launch.sh`: detached `srun --overlap` step in a held allocation.
- `substep_replay.py`: dt/n replay of stored plans.
- `witness_dt.py`, `clean_dt.py`: witness transfer across dt.
- `robust_table.py`: coarse vs robust solves per arm; `OBJ_ONLY=1` scores the held task metric.
- `closed_loop.py`: TVLQR execution at dt/n.
- `check_clean.py`, `gpu_hold*.sbatch`.

## 3. Results (all ABRFS + VGUARD, quick lane, GPU; "pose-robust" = the plan replayed open-loop at dt/2 still holds the object at
the goal pose over the last 6 states, pose part of the task metric < 0.01; scored with scripts/robust_table.py POS_ONLY=1)

| task | dt | seeds | coarse solves | POSE-robust | label |
|---|---|---|---|---|---|
| bar lift, backstop bar (`AllegroBBarLift40H`) | 0.04 | 30 | 17 | 3 | BBN |
| bar lift, backstop bar (`AllegroBBarLift20H`) | **0.02** | 20 | 13 | **7** | BB20N |
| bar lift, + pose polish (from BB20N plans) | 0.02 | 20 | | **10** (polish converted s4, 10, 11 of 8 tried) | BB20RF |
| bar push (`AllegroBBarPush40H`) | 0.04 | 10 | 5 | 0 | BBPN |
| bar push (`AllegroBBarPush20H`) | **0.02** | 20 | 14 | **7** | BBP20N |
| bar push, + pose polish | 0.02 | 20 | | **10** (polish converted s4, 7, 10 of 7 tried; s3 0.012) | BBP20RF |
| original screwdriver lift | 0.04 | 10 | 5 | 0 | SDLN |
| original screwdriver lift | **0.02** | 10 | 4 | **3** | SDL20N |
| original spatula lift | 0.04 | 10 | 2 | 1 | SPLN |
| original spatula lift | **0.02** | 10 | 5 | **2** | SPL20N |
| original brush lift | 0.02 | 10 | 1 | 1 | BRL20N |
| original PEN task (held pen, use) | 0.02 | 6 | 1 (s4: pen held 290/301 steps, pins 9.5-11.6 of 12 mm, pen ends 64 mm up) | 0 | PEN20N |
| original BRUSH SWEEP (held brush, use) | 0.02 | 6 | 0 (1.0-1.6) | 0 | BRT20N |
| (old bar, plain / + strict fine judge in the search) | 0.04 | 10 / 10 | 6 / 0 | 1-2 / 0 | OBN / OBJ |

Speed: after the one-off compile (~20-30 min cold per process; the dt-0.02 models are larger), a seed takes 30-500 s (median
~150 s at dt 0.02).  Rest-robust (incl. the at-rest velocities at dt/2) is ~0 everywhere: held objects vibrate in the grasp at
the finer step (pinning the contact time constant makes it worse, so it is not the REFSAFE stiffness change).

## 4. Findings worth keeping

- **Time convergence.**  At dt 0.04 the optimizer's plans end with command jumps that the coarse integrator absorbs (the
  servo time constant, kp 400 / kv 40, is 2.5 steps).  At dt/2 the hand shakes and loses the object.  This is not contact
  stiffness: REFSAFE clamps solref to 2 dt, but pinning it changes nothing.  It is not squeeze force either.
- **Fine judge inside the search hurts.**  It changes the search path: seeds that plain search solves robustly are lost.
  Certification after the search does not hurt.
- **Table support.**  The capsule-only table contact kills discovery (CL 2/10 vs the 4-sphere support 7/10 on the same seeds).
  The backstop keeps both.
- **Robot joint-velocity smoothness kills Allegro discovery** (`SMOOTH_KAPPA 0.01`: 0/7).  Object-speed hinges (`SMOOTH_OV`,
  `SMOOTH_AW`) did not help either.
- **Seed-dependent geometry in the MODEL is silently seed 0's for every later seed.**  The solver builds once; `update()`
  swaps only x0 / goal / costs.  11-25 `GripperCubeRaisedLift` was affected.  Put seed variation in the state.
- **Infrastructure.**
  - The V100 (pace-gpu) cannot run this stack (CUDA 13 ptxas has no CC 7.0).
  - The shared XLA autotune cache filled the scratch file quota on 11-29.  It is now blocked by a placeholder file;
    keep caches node-local.
  - `launch.sh` passes env via `env $*`: values with spaces break.  Use `FROM_US=`, not `XFLAGS`, for restarts.

## 5. Recommended next steps

1. Adopt dt 0.02 for Allegro grasping (`scripts/alg_recipe.sh`), report coarse AND pose-robust rates (robust_table POS_ONLY=1),
   and add the pose polish (`JUDGE_FINE=2 JUDGE_FINE_POSE=1 FROM_US=<plans>`) as a second stage for solves that are not yet
   pose-robust.  Never put the fine judge into the first search (it changes the search path for the worse).
2. The vibration at the finer step (objects held in place but rattling, at-rest velocities ~1 m/s / rad/s) is the remaining
   physics question: grasps planned in a model that resolves contact at dt 0.02 still rattle at 0.01.  Candidates: contact
   damping / solimp at fine dt, or charging squeeze-force rate in the plan.
3. Original USE tasks (pen, brush sweep) with the held-tool end condition are still hard (section 3); the push of the bar tool
   (pose-robust 7/20) is the strongest tool-use evidence.  Next: the same treatment for the screwdriver (turn with the blade in
   the slot: needs a slot-only torque model) and spatula (held spatula).
4. Gate check before making any of this a default: everything here is opt-in, so the old examples are unaffected; JUDGE_FINE /
   VGUARD were not run on the gate.
