# Speed + the five open issues of the automated pipeline (2026-12-02, after HANDOFF_general_pipeline.md section 8)

Rules (unchanged): one code path and one settings file for every task; nothing per task; honest judge (TGATE 0.5 mm,
TRUE_STEP sap) for gripper / Allegro, base law for the 2D tasks; solved = final < 0.01, robust = also < 0.01 at dt/2.
Any setting change is rerun on every task it can affect. No cost shaping for discovery, no prescribed grasps / approach.

Baseline to beat (automated stages, no polish; see NOTES_auto.md): pen lift 20/20 robust; screwdriver 9/20 (6 robust);
cube s40-47 1/8 (1 robust, interleaving); spatula 1/4 (1); brush 0/4; stack 0/8; tool tasks 0/4 each; old 2D tasks only
through the backbone (gate 114/114, PushT2dHard 7/8). Wall per seed 4-20 min CPU: ~50% abstract-model IPOPT, ~40% static
grasp checks + IK + transfer rollouts.

## Workstreams and file ownership

Shared files (scene.py, kin.py, lp.py, plan.py, abstract.py, auto_e2e.py) are edited only by the integrator (main
session), except for the small hooks named below. Each workstream writes new modules and its own log NOTES_<id>.md.

| id | owner | goal | new files | gate |
|---|---|---|---|---|
| S1 | agent | batched ALPAS for the abstract model + IPOPT finetune of the top-k (the hybrid that worked on the hand-written models) | scripts/auto/abstract_jax.py, scripts/auto/alpas_screen.py | on cube s40-47, pen s0-7, screwdriver s0-7: same or better accepted plans and transfer outcomes as IPOPT-only; abstract-model wall >= 3x lower |
| S2 | agent | batched transfer rollouts (all candidate controls of a seed in one MJX call on GPU) and vectorized static grasp checks | scripts/auto/batch_xfer.py | finals identical to the serial path (<= 1e-6) on 3 tasks; transfer + static-check wall >= 3x lower |
| S3 | agent | old 2D tasks through the automated stages: joint-chain objects (slide / hinge DOFs with damping), velocity servos, planar LP | scripts/auto/chain.py (scene extension, abstract model with generalized balance per DOF, velocity-servo controls) + a dispatch hook in auto_e2e.py | PushBox2d, PushT2dHard, PushSphere2d, FingersSphere2dRandomizedHard s0-7: automated (+ polish) vs backbone numbers |
| S4 | agent | tool chains: several free bodies, robot-tool, tool-object, object-environment contacts all scheduled; the tool's path free | scripts/auto/abstract_multi.py (+ hook) | spatula flip T20H, pen write T20H, brush sweep T20H s0-3: reported, any solve |
| S5 | main | stack transfer (plans converge with interleaving, transfer throws A) | | stack s0-7 solves |
| S6 | main | Allegro finger tracking on long handles (brush, spatula: tips 16-64 mm off plan before the lift) | | brush / spatula s0-3 |
| S7 | main | gripper robustness at dt/2 (4 of 6 polished cube solves fragile) | | cube robust count |
| S8 | main | parallel candidates per seed (process pool) | | same results, wall down |

Resources: GPUs g11 (S1), g12 (S2), g13 (S4 + main polish), g10 / g14 when available; CPU nodes c10-c16.
srun --jobid=<id> --overlap -n1 -N1 ... ; launch long runs detached (setsid nohup) and write done markers to
logs/auto/bench/done.log.

LP priors (HANDOFF_lp_gpu.md, startup cost reduced 2026-12-02 pm): before launching bench arms, prefill the cache files
auto_e2e.py loads (results/auto/lp_<task>_<seed>_K12.npz) with one GPU process:
  srun --jobid=<gpu> --overlap -n1 -N1 bash scripts/auto/lp_prior_worker.sh <Task>:<a>-<b> ...
(~0.06 s/seed batched after a ~10-40 s start); otherwise each CPU arm runs lp_ipm on CPU (14-72 s per seed).
Caveat: lp_prior_worker builds with Kin(S, 3000) (plan.py), auto_e2e with Kin(S, 2000): priors of newly prefilled seeds
come from a slightly different kinematic sample (same region structure). Existing cache files are kept by the worker.
