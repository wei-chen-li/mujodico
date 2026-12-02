# PACE session 2026-11-29 (afternoon): mechanisms from the workstation results, general fixes, cluster tests

Picks up from `handoff_2026-11-29_local/HANDOFF.md` (commit 6fda38b). Scripts in `scripts/`, results in `results/{cpu,gpu}`.

## 1. Mechanism synthesis (what the 11-29 local results add)

Common thread, both tasks: **the pipeline selects basins greedily on the true metric.** Every selection step (hand-off,
LFDDP descent, incumbent in the fidelity cycles, LPEC acceptance) keeps whichever plan scores lower *now*. On both tasks the
mode with the fastest early payoff is not on the path to the goal, and nothing in the loop can leave a mode once it is in it.

Cube stack, two separate failures (they multiply):
1. **Conversion (new, now understood):** even a carry hand-off is lost, because under the **at-T, literal-yaw** metric the
   *transient drag* scores better than the carry (KHCLF s1: carry 2.65 -> drag 0.307 inside 60 LFDDP its; that drag is
   3.88 on the held metric). Restarting from the carry under the **held, yaw-mod-90** goal (SymH) keeps it (0.098), and a
   second restart reaches 0.0109, the first physically stacked cube. So most of the conversion failure is in the
   *objective*, plus too little re-exploration from a good incumbent. The fix is a task definition plus an outer loop, not
   a contact trick.
2. **Discovery (still open):** a carry hand-off happens on 1-2 of 10 seeds. Every model-level homotopy tried so far (heavy,
   aniso, sticky, mass ramp, early switch, yaw floor, FEFF on the gripper) leaves this rate unchanged or lowers it.
   **New observation (this session):** in the PACE KHCLF census s0-9 the two carry seeds (s1, s5) are exactly the two
   seeds with cube A's start yaw ya > 0 (+15, +23 deg; all others -29..-2 deg). Chance alone: 1/45 (p ~ 0.02). If this
   holds on s10-29, the discovery failure is a wrist-yaw *direction* asymmetry. The jaws must rotate one particular way
   to straddle A, and the local descent only finds a straddle when that rotation is "downhill" from the approach. That
   ties it to the 11-26/27 cube-lift findings (jaw collapse by approach sector).
   Ghost-B / obstacle continuation was considered and dropped: cube *carry* (no obstacle) also fails into the push basin, so
   B is not the cause.

Allegro (ABRFS 22/37): FEFF + slack fixed **conversion** (10/11 pinches lift). The remaining misses are discovery:
(a) no approach (incumbent = do-nothing, every cycle restarts there), (b) wrist trap (near-side fingers touch first and
pin the wrist out of thumb reach; correlates with the bar being <= 34 mm from the wrist in y: 1/5 solve vs 13/18),
(c) pinch without lift. (b) and (c) are partial-contact incumbents, the same situation as the stack's carry, and a fresh
coarse re-exploration from the incumbent is what converted the stack carry.

## 2. Proposals (general-purpose, no cost shaping, no multi-candidate search)

- **P1. Held, symmetry-reduced objective as the task definition and selection metric, from scratch.** Charge pose + rest
  over the last 5 steps and take the goal modulo the object's symmetry group. Physically it is the same task (a stack is
  a resting state; a cube rotated 90 deg is the same cube). It removes the transient-drag optimum that kills carries. Never
  run from scratch with the KHCLF fixes; the older KSHR/KHSHR runs predate them.
- **P2. Outer restart to a fixed point.** Re-run the full pipeline (fresh coarse exploration, LFDDP, cycles, LPEC) from
  the returned plan until it stops improving. This is monotone: `u_inc` starts at the restart plan. It is a generic
  continuation step (one trajectory, no sampling). Evidence: stack chain 0.098 -> 0.0109 -> fixed point.
- **P3 (diagnostic first).** Test the yaw-sign / approach-sector hypothesis for stack discovery on 20 more census seeds.
  If it holds, the fix to look for is at the wrist-yaw level (e.g. symmetric wrist-yaw exploration in the first stage).
  That is a solver/actuation-level change; I'll design it only if the data supports it.

## 3. Runs queued (2026-11-29 ~14:15)

CPU (ice-cpu, coe-ice, 6 jobs x 24 cores / 170 GB, 6 slots each; queue `results/cpu/queue.txt`):
- `chain_stack.sh s 2`, s0-29: SHK0 = KHCLF on GripperCubeStackSymH from scratch (P1; ip dump for hand-off class), then up
  to 2 restarts SHK1/SHK2 (P2, FU2 settings + FEFF), stopping early when solved or not improving.
- Capsule on fixed B: FBK / FBA s1-9 (handoff §6).
- Census KHCLF (original task) s10-29 -> hand-off class vs ya sign (P3).
GPU (coe-gpu H200, one coe-ice + one coe-grade job, 6 Allegro processes per GPU; `results/gpu/queue.txt`):
- Fresh paired seeds s40-71: ABFS0 (= ABRFS) -> ABFS1 (one restart from its own plan, P2), and ABRS0 (= ABRRS baseline).

## 4. Log
- 13:46 GitHub not reachable from PACE (no credentials); user pulled 6fda38b.
- 13:55 Cancelled 7408229 / 7408230 (r3_cbw, stale round-3b census workers; only queue item left was KHCLF s8-9). All
  other queued jobs belong to other projects.
- 14:15 Submitted CPU 7411351-56, GPU 7411357 (coe-ice), 7411358 (coe-grade). GPU-minute caps on both QoS are mostly used
  by other projects' jobs, so the GPU jobs may wait.
- 15:15 Startup measured on running SHK1 restarts: first iteration after ~4.5-5 min (64-core node), > 7 min on the oversubscribed
  24-core nodes (load ~51 for 6 processes).  ~10-20% of a full stack run, x3 per chain seed.  XLA compile cache was node-local
  (every node cold; FEFF restarts cold again) -> pace_env.sh now points IPPAS_JAX_CACHE at a shared scratch dir
  (backup results/pace_env_pre_shared_cache.sh.bak).  The tracing-skipping export cache is disabled for every patched run
  (plfv_dump.py / mechlib.py set IPPAS_EXPORT=''): its key ignores the runtime patches.  Re-enabling needs a key over the
  patch sources + patch env vars and a bitwise check (not done; asked the user).
- 15:00 (user OK) Throughput changes:
  * LPEC_MAXR (opt-in in lfddp_v_dump_rs.py, backup results/lfddp_v_dump_rs_pre_lpecmaxr.py.bak): no LPEC rounds while the best
    true goal > LPEC_MAXR.  History over all result rows: full stack / capsule stack (not grasped) 0 LPEC solves in 321 runs
    starting > 0.1 (best gain 0.147 -> 0.028; others end >= 0.25), but LPEC DOES rescue elsewhere (142 solves from > 0.1:
    cube lift, grasped stack, 1 Allegro) -> pace_env.sh sets LPEC_MAXR=0.2 only for GripperCubeStack* / GripperCapsuleStack*
    without 'Grasped' (applies to the running chains' next stages too).
  * New pinned worker qworker2.sh (each slot taskset to its own CPUs) in 12-core / 60 GB / 2-slot jobs (6 cores per solver =
    4 per 24-core node), 12 jobs (7412183-94) on fragmented ice-cpu nodes.  All unstarted lines moved to queue2.txt; the old
    6-slot jobs take nothing new and finish their running chains.  Census extended to s30-49 (ya-sign test power).
- 15:40 RESULTS (partial; results/cpu/census_classes.txt):
  * Census KHCLF (original task) s10-49: CARRY 1 (s14), PUSH 16, NONE 22, FLICK 1.  With PACE s0-9: carries s1, s5, s14 = 3/50,
    all with ya > 0 (3/22 vs 0/28; P(all 3 in the ya>0 group | null) = 0.08).  The ya-sign effect is NOT confirmed (p 0.02 -> 0.08)
    and cannot explain the rate: 19/22 ya>0 seeds do not carry.  P3 not pursued further.
  * SHK0 hand-offs (SymH task, s0-12): NONE 6, PUSH 7, CARRY 0 -- the SymH stage-1 cost LOSES the carry seed s1 (NONE).
  * SHK0 full (s4-6, 10, 16-18, 22, 23, 27-29): 0/12; best s5 0.023 (near), s29 0.126; the rest 0.31-0.57 (push level).
    SHK1 restarts (7 done): every one identical to SHK0 (fixed point) -> P2 adds nothing from a push-level incumbent.
  * Allegro fresh s40-71: ABFS0 (ABRFS) 17/32; ABFS1 (one restart) 16/27 = same solves as ABFS0 on those seeds, but large gains on
    misses (s54 0.638 -> 0.178, s62 0.088 -> 0.014, s69 0.616 -> 0.010, s44 0.068 -> 0.033).  ABRS0 (ABRRS) 3/10 so far.
  * Capsule FB: FBK s1 2.75, s7 2.73, s8 0.49; FBA s4 1.52, s7 2.86 (0/5).

## 5. Why the cube stack fails (trace analysis, 16:00; an_geo on 40 census dumps, classify + endstate on SHK0 plans)
Three failures in sequence (scripts/endstate.py, results/cpu/census_classes.txt):
1. **Stage 1 (heavy x100, 0.5 N cap) can never hand off a grasp-and-lift.** The planning cube can't be moved, so the
   task cost is flat in the robot controls. The smoothed far-field attraction pulls the pads into a two-jaw straddle on
   36/40 seeds (an_geo 'ever'), but the straddle is not a stationary point. In 22/40 seeds the IP converges (status 0,
   |d| ~ 5e-4) back to the wrist hovering 150-210 mm up near its start pose (posture effort is the only non-flat term) ->
   census NONE. In 16/40 the cube gets shoved (PUSH). Only 6/40 still straddle at the hand-off, and their true rollouts
   push. No stage-1 plan ever lifts (lifting 10 kg with 0.5 N is infeasible). Removing the push basin this way also removes
   every reason to grasp.
2. **Stage 2 (true law, LFDDP) descends into the push basin.** 11/14 SymH full runs end PUSH with **jaws-on = 0**: A is
   shoved by the wrist / one pad along the table until it hits B's side (final A-B dxy 47-62 mm = face to face, A on the
   table, B shoved 5-35 mm, median 23). An ideal push removes 89% of the start metric (check_pace_tasks.py); the rest (z +
   B shift) needs a release-regrasp-lift, which no local step reaches. Restarts (SHK1) return the same plan (10/10).
3. **Placement when a carry exists (3/14 on SymH; 0 on the literal task).** A reaches B with its bottom 38-43 mm up (< B's
   50 mm top), catches B's side and shoves it 9-23 mm; it lands 9 / 43 / 51 mm off centre (s5 0.013 = the 9 mm case).
Not the cause: friction / mass do not touch any of the three (pushes use no grasp; sticky planning tables earlier -> NONE).
Problem-setup prediction (ideal-push share of the start metric): SymH 89%, fixed 15 cm platform with a point goal 72%,
"shelf" goal (A anywhere on the 15 cm platform: xy weight 1) 15% -> lift-like (lift has no push direction and solves).
- 16:20 Queued scripts/pace_tasks.py variants, KHCLF held recipe (as SHK0), s0-19 each, queue3.txt (13 jobs 7412777-89):
  Shelf15, Plat15, FixB (5 cm B fixed, out of cost), MuA15 (A friction 1.5), MassA3 (A x3). Interleaved by arm.
- Allegro paired (s40-61, 20 seeds): ABFS0 10/20 vs ABRS0 5/20.  ABFS1 restarts: 0 new solves in 32 (s69 0.010).
- 16:00 queue3: 9/13 jobs running (24 lines started), 4 waiting on free nodes.  Killed the 8 running SHK1/SHK2 restarts in the old
  p29_c jobs (restarts returned their input 10/10) and started scripts/reap_restarts.sh (login node) to kill new ones while the
  p29_c jobs live.  Kept: 11 SHK0 from-scratch runs (variant baseline) and the 6 capsule FB lines.
- 16:35 (user: the stage-1 failure is not covered by the setup variants -- correct: all of them keep the heavy x100 + 0.5 N cap
  stage 1, whose cost is flat in every variant).  Stage-1-targeted arms, prepended to queue3 (scripts/fpj_range.sh = lift recipe
  FPJMR: light planning A x0.3, inertia kept, no cap; at sigma 1 the smoothed pad forces can lift it, so a grasp-and-lift IS
  representable in stage 1; + held flags): S1Shelf (Shelf15, s0-19), S1Plat (Plat15, s0-19), S1ShelfA (Shelf15 plain A*, s0-9),
  S1Sym (SymH, s0-9; control, the 11-27 nx batch got 0/120 push with light-A stage 1 on the literal stack).  +3 big workers.
- 16:55 RESULTS (partial for the variants):
  * SHK0 complete: 0/30 (best s5 0.023, s29 0.126).  Capsule FB: FBK 0/8 (best s3 0.140), FBA 0/8.
  * Allegro paired s40-71 COMPLETE: ABFS0 (ABRFS) 17/32 vs ABRS0 (ABRRS) 9/32; discordant 12 / 2, exact McNemar p = 0.013.
    With the workstation pairs (13 / 3): ABRFS confirmed on fresh seeds.  One restart (ABFS1): 0 new solves.
  * Setup variants (heavy stage 1), s0-12ish: Plat15 0/13 (push to the platform side, 0.43-2.2), FixB 0/12, MuA15 0/10,
    MassA3 0/11 (as predicted: no effect), Shelf15 0/13 (CARRY 5 / PUSH 8, all ~0.16-0.29).
  * Stage-1 arms: S1Shelf 1/8 SOLVED-HELD (s8: 0.0020, held, lift 71 mm) + CARRY 5 / PUSH 2; S1Plat 0/16, PUSH 6/6 classified.
  * NEW failure on the shelf: grasps are now common (carry 5/8 and 5/13 vs 3/14 on SymH) but LOW: max lift 5-35 mm (A must rise
    >= 50 mm to clear the 5 cm step; the solve lifted 71 mm), A carried into the platform side -> metric ~0.2-0.26 (z unresolved).

## 6. Why shelf carries stop low (17:20; scripts/carry_probe.py, grip_probe.py; results/carry_probe_S1Shelf.txt, grip_probe_S1Shelf.txt)
- The plans never lift: while held, the wrist target stays 70-100 mm (A at 30-50 mm); A needs the wrist at >= ~125 mm (solve s8: 120).
- The grip is marginal: jaw targets sit at the contact width (~25 mm per jaw = ~0 squeeze force) and chatter up to 30-42 mm, opening the
  jaws mid-carry (s2, s6).  Physically squeezing is cheap (10 N at full command vs 0.41 N needed per jaw).
- Probe from the settled hold (squeeze -dj x wrist lift +dz): s8 (solve) holds under any lift; s2: squeeze alone worse (0.56), lift alone
  worse (1.25: A slips), squeeze + lift together better (0.209 -> 0.17, A to 105-128 mm, held 93-98%) -- a coupled two-actuator descent
  direction a local step does not take; s6, s16: no squeeze/lift combination holds (bad grasp geometry, hold 0.2-0.5).
- Why the squeeze is weak: discovery explorations scale jaw effort by rho 55 (--effort-amax 0.1 --effort-act 6,7, the lift recipe's
  anti-collapse jaw-hold term), so explorations hand off minimal-squeeze grips; LFDDP (task R) does not repair them -- hypothesis: its
  smoothed contact (far-field margin 1 cm) holds A with little squeeze, the true law does not.  Test queued: S1ShelfNJ (no jaw scaling).
- 17:45 (user) planning grip margin: support_patch.py PLAN_MODEL_REST (opt-in; backup results/support_patch_pre_rest.py.bak): with
  PLAN_STAGE set, every other planning model (later explorations, LFDDP, cycles) is built from PLAN_MODEL_REST; judge = true task.
  Verified routing: stage 1 A 30 g pad mu 0.6 | LFDDP A 100 g mu 0.6 | judge mu 1.2.  pace_tasks: ...Mu05 (pad + A box friction x0.5).
  Queued S1ShelfMu (S1Shelf + mu 0.5 planning, s0-19) and S1ShelfNJMu (+ no jaw scaling, s0-9).
- 18:10 RESULTS (complete unless noted): setup variants with the heavy stage 1, s0-19: Plat15 0/20, FixB 0/20, MuA15 0/20 (s5 0.023),
  MassA3 0/20, Shelf15 0/20.  Stage-1 arms: S1Plat 0/20 (push), S1Sym 0/10, S1Shelf 1/19, S1ShelfA (plain A*) 1/10.
  Grip fixes: S1ShelfMu (planning friction x0.5) 0/7, mostly ~0.25 = no lift (WORSE: grasps get harder to find); S1ShelfNJ (no jaw
  scaling) 0/10 (S1Shelf 1 + 2 near on the same seeds); S1ShelfNJMu 0/5.  Neither grip fix helps.
- 18:15 LOOPHOLE in Shelf15 (xy weight 1; scripts/near_decomp.py): the many 0.010-0.015 near-solves are A held IN THE AIR BESIDE the
  platform at shelf height (z error < 4 mm, xy error 96-112 mm, platform half-width 75 mm).  Real solves: S1Shelf s8 (43 mm), S1ShelfA s2
  (49 mm).  But the solver now lifts A to 75 mm and holds it in ~10/29 runs -> grasp-and-lift discovery works on this setup.
  Fix: Shelf15W4 (xy weight 4: success = A's centre within 50 mm = fully on the platform).  Re-judged under W4: S1Shelf 1/19 (CARRY 13,
  PUSH 5), S1ShelfA 1/10 (CARRY 7), S1ShelfNJ 0/10 (CARRY 9).  Queued S1W4 (light-A stage 1) and S1W4A (plain A*) planned on W4, s0-19.
- 18:40 (user: consolidate jobs under the per-user submit limit) scripts/multi_worker.sbatch: ONE job = N tasks x 6 cores
  (--ntasks N --cpus-per-task 6 --mem-per-cpu 4500M), Slurm places tasks on any nodes with free cores; each task runs
  qworker_task.sh with 1 slot (cgroup-confined to 6 cores, same per-solver throughput as the pinned 2/4-slot jobs).  Smoke test
  7414815: 4 tasks over 2 nodes, nproc 6 each.  Remaining lines moved to queue4.txt; pending small jobs cancelled; running small jobs
  exit after their current line.  Use this for all new CPU work: e.g. sbatch --ntasks=16 multi_worker.sbatch (counts as 1 job).
- 18:55 W4 (xy weight 4) planned directly: S1W4 0/13 (PUSH 12 / CARRY 2 of 14 classified), S1W4A 0/8 (PUSH 6 / CARRY 2), metrics 0.22-0.33
  = push to the platform side.  The xy incentive needed for real placement brings the push basin back (ideal-push share 15% -> ~37%).
  S1ShelfNJ complete (weight-1 objective): 0/20 but 8 hover near-solves 0.010-0.018; re-judged under W4: CARRY 15 / PUSH 5.
  => tradeoff: discovery of grasp-and-lift needs a z-dominant objective; placement needs xy weight; one fixed objective can't have both.

## 7. Big immovable block (19:20, user: make the task easier)
pace_tasks._block: B = axis-aligned block (half-width HW, 5 cm tall), fixed (damping), out of the cost, near face at x = 0; pads now
collide with it (conaffinity |= 1; 4 more contacts).  A starts on the +x side GAP from the face (y +-min(8 cm, HW-3 cm), yaw +-0.5);
goal A at rest on the block-top centre, yaw = start yaw.  scripts/check_block.py: A rests (0.1 mm), goal stable, block moves 0.1 mm,
pads stop on the block top (55 mm centres, r 6), ideal push-to-face removes: B30G1 9%, B15G1 13%, B30G3 24%, B30G10 55%.
Queued in order of expected yield (queue4, multi job --ntasks 30): BK1 (30 cm, 1 cm gap), BM1 (15 cm, 1 cm), BK3 (30 cm, 3 cm),
BK10 (30 cm, 10 cm); each with L = light-A stage 1 (fpj_range) and A = plain A*; s0-19.
- 19:25 Per-JOB CPU-minute caps (MaxTRESMinsPerJob): coe-ice cpu=30720, coe-grade cpu=46080 -> a multi job's tasks x 6 x minutes must
  fit: 5 h walltime -> 17 tasks (coe-ice), 25 tasks (coe-grade).  Submitted one of each for the block queue.
- 20:00 BLOCK RESULTS INVALID (BK*/BM* labels, 28 rows, 0 solved): plans tip A over 53-80 deg and push it 35-42 mm INTO the block
  (scripts/penetration.py): only A's 4 bottom corner spheres collided with the block.  (BM1A s0 is the one honest partial: A on the
  15 cm block's near edge, 72 mm from centre.)
- 20:10 FIX GripperBlockC*: A gets all 8 corner spheres + 6 face-centre spheres (flush).  Bottom corners keep bit 4 (block); top
  corners + face centres use bit 16 (block only; block conaffinity |= 16).  Bit 16 is needed: table_contacts.py strips bit 4 from
  the bottom-corner DROP spheres entirely when any non-DROP geom shares it (first attempt left the bottom corners colliding with
  nothing -> A sank through the block top).  Checks: rest at start / goal 0.1 mm; replaying the exploit plans now penetrates
  0.7-7.8 mm (was 37-42).  ~30 contacts.  Queue4 replaced with CK1, CM1, CK3, CK10 (L/A, s0-19); invalid runs killed.
- 20:45 (user: fewer contacts; box-box is unstable -> not used) GripperBlockD*: 19 contacts (C: 30, original exploitable: 20).  6 face
  spheres -> 1 inscribed sphere (r 25 mm, bit 16); block-table contact off (block held by damping; drift 0.0 mm); only the lower pad
  sphere per jaw collides with the block (bit 32); B helper spheres off.  Checks: rest at start/goal ok; exploit replay penetration
  0.7-6.1 mm.  scripts/count_contacts.py.  C runs started iterating after ~32 min of compile; the 45 running C lines (CK1, CM1, 5 of
  CK3) continue; the 35 unstarted lines switched to D (labels DK3, DK10).
- 21:05 C model STILL EXPLOITABLE: CK1A s6 ends with A 33-42 mm inside the block, tilted 51 deg (block top edge between A's corner /
  face-centre spheres when A is tipped over the edge).  The 3-plan replay check missed it.  C results (CK1/CM1/CK3, 0/21, mostly
  PUSH = A pressed against the face and slid partway up) discarded; all C runs killed.  Requeued DK1, DM1 (L/A, s0-19) and DK3 s0-5 on
  the 19-contact D model (inscribed sphere fills A's interior) at the front of queue4; +1 coe-grade 25-task job.
- 21:25 Replaying all 28 C plans (scripts/replay_pen.py): worst A-block penetration C 30 cm 41.7 mm / 15 cm 44.4 mm; on D 38.9 / 13.1 mm
  (median of per-plan worst: D 2.4 / 6.7 mm).  The 38.9 mm case (CK1A s6 on D, scripts/pen_detail.py): penetration jumps 0 -> 39 mm
  in 5 steps with every sphere incl. the inscribed one inside = A tumbling near the block's y-side tunnels within one 0.05 s step.
  Direct push test (scripts/press_test.py, jaws closed, wrist target up to 100 mm inside the face, 60 N wrist limit): 0.2-0.5 mm ->
  the face holds against force; only fast motion tunnels.  The D runs' own plans will be checked with replay_pen.py.
- 21:20 Another session (handoff_2026-11-29_tools) added `import tool_tasks` to plfv_dump.py at 21:09; import tested ok with pace_tasks.
- 21:55 D RESULTS (19 contacts), 0/59 solved: DK1 L 0/7 A 0/8, DM1 L 0/7 A 0/8, DK3 L 0/10 A 0/18, DK10 A 0/1.  Mostly PUSH-class, but
  several plans put A ON the block top (A z 75 mm): DK3A s6 = A 3 mm from the centre, 5 mm high, still settling (metric@T 0.052, held
  0.163, no penetration) -- the first near-solve on the block; DM1A s8 20 mm off (0.077 at T); DK1A s0 41 mm off; DK3L s6 / DK1L s8 /
  DK3A s13: A on top lying on its side (rolled up the step).  Penetration (replay_pen.py on the D plans): median per-plan worst ~4.5 mm;
  3 of 59 tunnel 40-58 mm (DK1L s14, DK3A s16, s18), all scoring worse (1.1-2.1) than the honest partials.
- 21:55 SPEC ERROR (mine): the block tasks scored A's yaw (goal = start yaw, weight 1); the user was told yaw is ignored.  Added
  GripperBlockD*Y0 (A orientation weight 0).  Re-judged all D plans on Y0: still 0 solved (DK3A s6's residual is at-rest).
- 22:00 queued planning on the yaw-free goal: YK3, YM1, YK1 (A* and light-A, s0-19), after the remaining D lines.

## 8. Physical contact + stay-at-goal (23:15, user: flings / goal-then-off look nonphysical)
- Flings: 62/115 D plans peak > 0.5 m/s (up to 3.7); ~15 right after 11-58 mm penetration (stored contact energy).  Cause: underdamped
  object contacts (damping ratio 1, time constant floored at 2 dt = 0.1 s).  scripts/stiff_test.py (sim_true cache keys on geometry
  only -> cleared per case): damping ratio 2 caps worst-plan replays at 0.2-0.3 m/s, < 4 mm; + tc 0.02 refsafe-off + wrist 20 N: < 2 mm.
- Goal-then-off (few plans, e.g. DK3L s1, DM1L s2): wrist travels 60-310 mm after the closest approach -> posture pull home + only the
  last 5 steps scored.
- Replays of LEGIT solves also break under the new law (open-loop plans are tuned to the exact contact law; scripts/legit_test.py), so
  only re-planning can validate the new physics.
- First big-block solve (old law, yaw-free): YK3L s3 0.0048 held, grasp 35 steps, lift 94 mm, centred, persistent, max pen 1.5 mm.
  YK3A s13 (0.025) is a 246 mm fling.
- Queued E1 (damping ratio 2), E2 (+ tc 0.02 refsafe off + wrist 20 N), E3 (E2 + HOLD_K 20, HELD_SEL 20) on the 30 cm / 3 cm yaw-free
  block, A* and light-A, s0-19 (60 lines).  scripts/guard.sh: a line starts only if its job has >= 100 min left (else back to the queue).
- 23:25 ice-cpu had 61 free cores: replaced the pending 17/25-task jobs by 10 x 6-task jobs (8 coe-ice, 2 coe-grade).
- 00:00 (user: free coe-grade for another project) moved pending 7419574/75 to coe-ice (scontrol update QOS); 7415629 (running, coe-grade) ends ~00:10. Use coe-ice for new jobs.
- 01:15 E results (24 rows, 0 solved; E1 A* s12 near: A 1 mm from centre, 7 mm high, settling).  Deep penetrations remain in E1/E2 plans
  (E1K3A s4 46.5, E2K3A s14 56.4, s1 49.9, E2K3L s14 43.0 mm); E3 max 10 mm.  scripts/pen_trace.py + jaw_force.py: all four are SINGLE-STEP
  launches -- A at rest (0.01-0.07 m/s), jaw servo forces 0.1-7 N, wrist < 10 N, then 1.2-2.2 m/s and up to ~100 mm in one 0.05 s step,
  ending inside the block (E2K3A s1: A 25 mm from the block, held by one jaw, before the launch).  Not geometry, not applied force:
  the impulse (0.12-0.22 N s) is 2.4-4.4 N over a full step, about what the jaws and wrist apply -> suspect a bad true-law contact step.
  GIFs 15-20 added to the gallery (artifact HYYCXL6ZSN4eJ6ZUiE18P4 v2).  Next: reproduce one launch step in isolation and inspect the
  contact solve (which contact carries the impulse; solver residual / iterations).

## 9. Step isolation (01:30) and autonomy session (user away 8 h from ~01:40)
- scripts/step_iso.py on 3 launch events (E2K3A s1 k54, E2K3L s14 k76, E1K3A s4 k75): reproduced exactly (1.2-2.2 m/s from rest in
  one step).  Knockouts: no pads -> 0.01-0.04 m/s; no table -> 0.01-0.24; no block -> no change (s1) / 0.03-0.10.  The SAME step as
  2 substeps (dt 0.025): 0.01-0.06 m/s; 5 substeps similar.  Native MuJoCo at dt 0.05: 0.37-0.48 m/s; with 10 substeps 0.00-0.11.  200
  iterations / tol 1e-12: 8.49 m/s (WORSE) -> not a convergence failure: the exact discrete-time solution at dt 0.05 of a pad pressing
  A on the table is the launch.  => time-step artifact of pad-A-table contact; geometry is not the cause; a finer step removes it.
- 01:40 user (away 8 h): follow handoff_2026-11-30_speed/HANDOFF_SPEED.md (GPU for gripper, all seeds per process, fast.sh,
  EXPORT_PATCHED=1, ITER_CAP); remove the physics artifacts; a fast general recipe; simpler geometry allowed.  Cancelled all CPU
  multi jobs and queue4 (CPU, 0.05 s artifacts).  E1/E2/E3 partial results stand as recorded above (0/24, contaminated by launches).
- 02:00 PLAN (autonomy): (1) general physics fix = finer time step, pace_tasks.fine(): <Task>F2 = DT/2, HORIZON x2 (same 4.5 s), same
  continuous-time objective (R x1/2, Qf x2; metric unchanged), HOLD_K/HELD_SEL 10 (= 0.25 s).  No solver change.  (2) regression: cube
  lift FPJMR at dt 0.05 (LF1) vs F2 (LF2), seeds 40-59, same GPU.  (3) block 30 cm / 3 cm yaw-free: F2 vs dt 0.05, light-A (S1 recipe,
  fpj_range) and A*; plus F2 gap-1 / 15 cm arms.  All via handoff_2026-11-30_speed fast.sh quick (EXPORT_PATCHED, LPEC off,
  ITER_CAP 1050 block / 900 lift), one process per arm, all seeds, GPU.  Audits after: classify_pace, fling_goal, replay_pen.
- GPU: coe-grade left free (user).  pace-grade runs on partition ice-gpu (not coe-gpu); its submit limit (10) is shared with other
  projects.  scripts/gpu_lines.sbatch: runs a lines file concurrently on one GPU; duplicates submitted on several GPU types / QoS, the
  first to start claims the file (mkdir) and cancels its siblings.  results/fine/lines_g1.txt (block F2 vs F1, both recipes),
  lines_g2.txt (lift F2 vs F1, block gap-1 and 15 cm F2).
- 02:30 fine-step (F2) GPU runs: launches PERSIST at dt 0.025 (scripts/jumps.py: BF2A s0 1.91 m/s in one step from rest, straight UP).
  step_iso at dt 0.025 (results/step_iso_fine.txt): again pads + table needed, block irrelevant, 2 more substeps remove it -> the optimizer
  exploits the discrete contact law at ANY dt (a way to pop the cube up without grasping).  Halving dt only moves the exploit.
  contact_forces.py at the launch step: table corners carry 2.4 N each while pad1 at +0.9 mm (not touching) carries 3.4 N.
- 02:40 Another session (handoff_2026-11-30_allegro) added JUDGE_FINE=n (judge also rolls each candidate at dt/n, key = worse) and VGUARD
  (object out of workspace / > 3 m/s -> invalid) to lfddp_v_dump_rs.py, and SMOOTH_AW to smooth_patch.py.  Their finding: ABRFS Allegro
  "17/32" solves -> only 2/17 survive dt/2.
- 02:45 scripts/finejudge.py (same controls at dt/2): EVERY solve / near-solve of this session is FRAGILE: block YK3L s3 0.0048 -> 4.21,
  shelf S1Shelf s8 0.0025 -> 0.83, YK3A s13/s16/s1 -> 1.1-4.2, SHK0 s5 0.018 -> 5.88, E1K3A s12 0.048 -> 3.49.
- 02:55 scripts/witness_block.py: a scripted grasp-lift-carry-place-release on GripperBlockD30G3Y0H solves s0-4 with held metric 0.0000
  at dt 0.05, 0.025 AND 0.0125, penetration 0, peak cube speed 0.23 m/s.  => the task is feasible and robust; the optimizer's plans are
  fast (1-2 m/s) and exploit the discrete law.
- 03:00 General recipe under test (no task knowledge): (1) JUDGE_FINE=2 + VGUARD=1 (selection only accepts dt/2-robust plans);
  (2) quasi-static prior SMOOTH_OV=10 above 0.3 m/s + SMOOTH_AW=0.2 above 2 rad/s (charges nothing for witness-like motion).
  results/robust: Q1L/Q1A (block, light-A / A*, + JF), Q2L/Q2A (+ JF + SMOOTH), LJ/LJS (cube lift FPJMR + JF, + SMOOTH; regression),
  s0-19 (block), s40-59 (lift), dt 0.05, quick.  Controls still running: BF2A (F2 A*, no judge), LF1 (lift FPJMR, no judge).
  Superseded/killed: BF1L, BF1A, BF2L, LF2, BG1L, BM1L.
- 03:10 QW: warm start from the scripted witness (--from-us results/robust/witness/W_{seed}.npz), A* + JF + VGUARD, s0-4: does the pipeline keep a robust plan?
- 04:40 LOST ~1h45 of GPU: the two gpu_lines jobs (7421652/7421657) ENDED when their own lines finished (02:29 / 02:57) and took
  the detached launch.sh steps with them (LJ/LJS never ran; Q1/Q2 cut after 3 seeds).  Fix: results/robust/hold.sbatch (sleep-only
  holder, as the allegro session does); arms are launched into it with launch.sh.  Now 2 x coe-ice holders (7424261/62, coe-gpu)
  + 2 pace-grade pending.
- 04:40 RESULTS before the cut: QW (warm start from the scripted witness, A* + JUDGE_FINE=2 + VGUARD) s0-4: all kept at 0 iterations,
  metric 5e-6, fine 1e-6, valid -> the pipeline keeps a robust plan when it has one; the problem is DISCOVERY.  Q1L/Q1A (block +
  judge, no prior) s0-2: 0/6, audit = PUSH x6 (held 1.6-3.4), no launches (vmax <= 0.48), one 11 mm penetration.  With the
  artifacts filtered out, every plan is the push basin.
- 04:45 BACKBONE CHECK (scripts/finejudge.py, HELD_K=0 = final state, which is what GripperCubeLift scores): LF1 (cube lift FPJMR,
  GPU quick, s40-59, unjudged) 15/20 true_ok at dt 0.05 -> 0/15 at dt/2 (0.40-9.3).  Mechanism (scratchpad liftfine.py): the plans
  lift in the LAST 3-4 steps at ~0.6 m/s and are timed to stop exactly at T (metric 0.64 one step before T, 0.0006 at T).  s42/s44:
  at dt/2 the cube is still grasped and lifted but the final-state timing misses (cube z 0.094 vs 0.104) = terminal-only objective
  fragility, not an exploit.  s57: at dt the wrist presses down to z 0.064, at dt/2 it is held at 0.098 (stiffer contact; refsafe
  time constant = 2 dt) -> jaws close at the wrong height, no grasp = compliance-dependent.  => the backbone's gripper "solves" are
  also not dt-robust; a robust recipe needs a settled (held) goal and slower motion, not only a stricter judge.
- 04:50 Launched (2 x GPU, 3 arms each, all + JUDGE_FINE=2 + VGUARD, quick, results/robust):
  LH = GripperCubeLiftH (held goal, 5 stages) FPJMR planned on GripperCubeLiftM03H | LHS = LH + quasi-static prior (SMOOTH_OV 10 @0.3
  m/s, SMOOTH_AW 0.2 @2 rad/s) | LJ = original terminal lift + judge (honest backbone number); s40-59.
  Q2L / Q2A = block 30 cm / 3 cm yaw-free held, light-A / A*, + judge + prior; QG1A = block 1 cm gap (push share 9%) A* + judge + prior; s0-7.
  NB: fpj_range.sh sets JAX_PLATFORMS=cpu; pass JAX_PLATFORMS= (empty; =cuda hides the cpu device the solver also needs).  fast.sh
  does not search handoff_2026-11-30_speed/scripts: give fpjmr.sh by full path.
- 05:31 Block + judge + quasi-static prior (Q2L / Q2A / QG1A, s0-3 each): 0/12, metric 2.3-3.5 = essentially no progress (worse than
  judge alone, Q1: PUSH 1.6-3.4).  Killed at 05:43.
- 05:31 Lift arms (not judged in-loop: fpjmr.sh uses LFV=dumprp, which has no JUDGE_FINE; the flag was silently ignored): LJ 12/20,
  LH (held goal) 7/13, LHS (held + prior) 6/11 raw.  Offline dt/2 (finejudge): ALL fragile (LJ 0/9, LH 0/1, LHS 0/1 of the solves).
- 05:20 CONTACT-CONSISTENT JUDGE.  refsafe clamps solref tc to >= 2 dt, so the dt/2 replay also makes every contact 4x stiffer (a
  different model).  pace_tasks.tc_floor / fine_tc(name, k) (<Task>F2T: tc floored at 2 x base dt; at the base dt the rollout is
  bit-identical, checked: max |dx| 0.0); finejudge.py FJ_TC=1; lfddp_v_dump_rs.py JF_TC=1 does the same inside JUDGE_FINE (backup
  results/lfddp_v_dump_rs_pre_jftc.py.bak).  Re-judged: witness QW s0-4 ROBUST (0.0000 -> 0.0000); LF1 0/15, LJ 0/9, LH/LHS 0/2
  still fragile -> the stiffness change was NOT the cause.
- 05:30 Plans at a finer step are also fragile: LF2 (lift planned at dt 0.025, 13/16 solved) judged at 0.0125: 0/13 robust
  (tc-fixed: 3 within 0.01-0.05: s44 0.044, s46 0.030, s51 0.0102 -- closer than at dt 0.05, where none are near).
- 05:35 Knife-edge test (scratchpad squeeze.py): closing the grip target of the 14 LF1 solves by 5 / 10 / 20 mm throughout breaks ALL
  of them even at the plan's own dt (0/14 at every offset).  Closed-loop TVLQR (scripts/cljudge.py: true law linearised along the
  coarse trajectory at smoothing 0.01 or 0.001 -- at 0 the Jacobians are NaN; Riccati on metric_Q; executed at dt/2): no rescue
  (s42 0.45 -> 0.35, s41 / s44 worse, 5+).  Contact linearisations are huge (|A| up to 1e4).
  => The optimizer's grasp solves (backbone lift included) are knife-edge open-loop control sequences; dt/2, a 5 mm grip change or
  linear feedback all lose the cube.  The scripted witness survives all of these.
- 05:43 Judge IN THE LOOP for the backbone (does selection-by-robustness find robust lifts?): LRJ = GripperCubeLiftH FPJMR via
  LFV=dumprs + JUDGE_FINE=2 + JF_TC=1 + VGUARD | LRJS = + prior | LRJT = terminal GripperCubeLift, same judge; s40-59, GPU 7424262.
- 05:48 Q3L / Q3A: block 30 cm / 3 cm yaw-free held, light-A / A*, + JUDGE_FINE=2 + JF_TC=1 + VGUARD (no prior), s0-7, GPU 7424261.
- 05:55 pace_tasks.damp(name, zeta): every geom solref damping ratio -> zeta (<Task>Z20).  LRZ = LRJ on GripperCubeLiftHZ20 (planning model GripperCubeLiftM03HZ20), GPU 7424261.
- 06:38 JUDGE IN THE LOOP KILLS THE BACKBONE'S DISCOVERY: LRJ (held lift) 0/11, 10 of them at 0.638 = the start metric (the robust
  plan the judge keeps is "do nothing"); LRJS (+ prior) 0/10, best s46 0.029 at dt AND dt/2 (a robust partial lift); LRJT (terminal
  lift) 0/9, partials 0.10-0.32; LRZ (overdamped contact zeta 2) 0/10, best s46 0.089, s42 0.112; block Q3L/Q3A 0/8 (3.1-3.4).
  => when acceptance requires dt-robustness, the backbone finds no robust grasp on the SIMPLEST task; the stack's failure is not a
  stack problem.  Killed LRJ, LRJT, LRZ, Q3L, Q3A (06:42); LRJS continues.
- 06:42 Only lead toward robustness so far = finer planning step (LF2: 3/13 near-robust vs 0/15 at dt 0.05).  Launched with the judge in
  the loop: LRF2 = GripperCubeLiftF2 (dt 0.025, refsafe tc 0.05; plan GripperCubeLiftF2M03) | LRF2T = GripperCubeLiftF2T (dt 0.025,
  tc floored 0.1 = the dt-0.05 contact model integrated 2x finer; plan GripperCubeLiftM03F2T); judge at dt 0.0125 (JF_TC); ITER_CAP
  1200; s40-49 on 7424261, s50-59 on 7424262.
- ~07:30 (results read 09:05; the session died ~06:50 and the GPUs sat idle ~2 h) FIRST dt-ROBUST GRASP SOLVES, judge in the loop:
  LRF2T (cube lift planned at dt 0.025 with the dt-0.05 contact model, tc floored 0.1; JUDGE_FINE=2 + JF_TC) 7/20 robust
  (s42 s43 s46 s51 s53 s57 s59) + 4 near (0.010-0.023); LRF2 (dt 0.025, refsafe tc 0.05) 5/20; LRJS (dt 0.05 + prior) 0/20.
  Offline check (finejudge FJ_TC, dt/2): identical 7/20.  At dt/4 (0.00625): s42 0.013, s46 0.021, s53 0.010, s41 0.018, s52 0.024 stay
  lifted (small error), s43 s51 s57 s59 break (1.5-4.6) -> robust to one halving, only partly to two (vs dt-0.05 solves: 0/15 at one).
  => recipe candidate: plan at dt 0.025 on the fixed contact model + contact-consistent fine judge in the loop.
- 09:10 Launched the same recipe on the block (GripperBlockD30G3Y0HF2T, plan GripperBlockD30G3Y0HM03F2T / A*, HOLD_K=HELD_SEL=10,
  JUDGE_FINE=2 JF_TC=1 VGUARD, ITER_CAP 1200): BT2L / BT2A s0-7, 2 seeds per process on 4 GPUs (holders end ~10:50).
- GIFs 21-26 (scripts/render_gifs.py now takes file_task / rep for dt/2 replays; spec results/gif_spec_robust.json).
- 09:35 (user: plan everything at 0.025? horizon too long) timing.py: robust dt-0.025 lift solves reach the goal at 0.5-1.3 s of 2.5 s (s57 2.45 s).  pace_tasks.horizon(name, sec) -> <Task>S<ds>.  LS15 = plain dt 0.025 lift (refsafe contacts) at 1.5 s (60 steps), judge in loop, s40-59; BS30L = block dt 0.025 plain contacts, 3.0 s (120 steps), light-A, s0-3.
- 09:40 Gallery v3 (artifact HYYCXL6ZSN4eJ6ZUiE18P4): new top section "Robustness" with GIFs 21-25, 27, 28 (LRF2T s53 robust lift
  at dt 0.025 and at 0.0125).  User (09:40): keep improving the solve rate, then the harder tasks (stack); largely unattended ~8 h.
- 09:45 BT2L / BT2A (block at dt 0.025, tc fixed, judge in loop, 4.5 s): 0/16, all 3.1-3.3 (= do nothing).  Lift with the judge in
  the loop: seeds the unjudged dt-0.025 run (LF2) solved (s45, s50, s55) end at 0.638 = the judge rejects every fragile
  intermediate, so the search never gets an incumbent to refine.  Next: soft judge, JUDGE_FINE_LAM (key = coarse + LAM * relu(fine
  - coarse)): fragile near-solves still count as progress, robust ones rank better; acceptance stays hard (scripts/sumrob.py:
  robust = max(true, fine) < 0.01).  LSLT (F2T) / LSL (F2 plain) lift, LAM 0.2, s40-59 (5 seeds per process, 4 GPUs).
- 09:50 GPU: coe-ice holders blocked by MaxGRESRunMinsPerUser (per-user GPU run-minutes, shared with other projects' coe-ice
  jobs) -> 4 h coe-ice holders (7429118/19) + pace-grade h200 / l40s / h100 (7429120/21/7429086).  scripts/sumrob.py = summary.
- 10:25 SOFT JUDGE (LAM 0.2): LSLT (F2T) 2/17 robust but 11/17 within 0.05; LSL (F2 plain) 1/13 robust, 6 within 0.05 -> the search reaches
  near-solves far more often (LRF2T: 11/20 near incl. robust) but settles on fragile ones.  Shorter horizon hurts: LS15 (1.5 s lift)
  1/16 robust (vs 2.5 s: LRF2 5/20); BS30L (3 s block) 0/4.  Dropped short horizons.
- 10:30 TWO-STAGE (no code change): soft-judge search, then strict-judge polish warm-started from its plan (--from-us, as QW).
  PLT = polish of 12 LSLT non-robust seeds, PRT = polish of 6 LRF2T near seeds (LAM 1, JF_TC, F2T).  Block with the soft judge:
  BSL (light-A) / BSA (A*), F2T, 4.5 s, s0-7.  GPUs: pace-grade h200 7429120, l40s 7429121.
- 11:28 Two-stage polish: PLT 5/12 rescued -> LSLT + PLT = 7/20 robust (s40 43 46 51 52 53 57); PRT 1/6 -> LRF2T + PRT = 8/20.  No clear gain
  over the strict judge alone (7/20): robust lift rate ~35-40% whichever way.  Block soft judge BSL / BSA 0/10 (3.2-4.4).
- 11:30 WHY THE BLOCK DOES NOTHING AT dt 0.025: plan_goal_sigmin ~ 3.2-3.3 (= start) in BT2/BSL/BSA rows -> the IP exploration stage
  (planning model, 180 steps) never gets anywhere; nothing reaches the true-law / judge stage.  At dt 0.05 the same stage explores
  (Q1A s0 plan 1.45; YK3 raw near-solves).
- 11:35 COARSE-TO-FINE IN TIME: discovery at dt 0.05 (existing plans), controls repeated x2, strict-judge polish at dt 0.025 (F2T,
  --from-us).  scripts/upsample.py picks the best stored plan per seed (held metric at dt).  UPB = best of YK3L/YK3A s0-19 (s3 0.0048,
  s16 0.022, s13 0.025, s1 0.031, s5 0.099 ...); UPL = LF1 s40-59 (15/20 raw solves).  CFL (lift, s40-59), CFB (block A*, s0-19),
  CFBL (block light-A, s3 16 13 1 5 10); 5 GPUs.
- 12:00 COARSE-TO-FINE FAILED: CFL 1/19 robust (0.0097 s44), CFB 0/14, CFBL 0/6, and most block seeds end WORSE than the warm start
  (s3: 0.0048 at dt 0.05 -> 3.97).  The strict judge scores a fragile warm start like doing nothing; the search then drifts.  Fragile
  plans are not locally repairable: the judge is a separate pass/fail rollout with no gradient toward robustness.
- 12:05 CAPS SCALED WITH THE HORIZON (at dt 0.025 the horizon doubles but --ip-cap-first 330 / ITER_CAP were tuned for dt 0.05):
  LRC = lift F2T strict judge, --ip-cap-first 660 (XFLAGS, last wins), ITER_CAP 1800, s40-59 (vs LRF2T 7/20); BCN = block F2T light-A,
  NO judge (does the exploration stage move?), cap 660, ITER_CAP 2100, s0-7; BCJ = same + strict judge.  4 GPUs, 2 seeds per block proc.
- 12:32 CAPS x2: LRC (lift F2T strict, --ip-cap-first 660, ITER_CAP 1800) 9/20 robust (s42 43 45 46 51 52 53 57 59), 12 within 0.05 = best
  lift so far (LRF2T 7/20).  Block still frozen at dt 0.025: BCN (no judge) 0/7 at 2.6-3.3, BCJ 0/7 at 3.2-3.3.
- 12:40 BF2A (block, dt 0.025 plain contacts, A*, no judge) DID move (s2 0.0069 raw, s1 0.057, s9 0.33) but finejudge FJ_TC (held K10):
  all fragile (s2 0.44 -> 30, s1 -> 4.5) = progress at dt 0.025 is still exploit-driven.
- 12:45 KEY STRUCTURE (lfddp_v_dump_rs.py): LFDDP linearises and rolls the LIFTED PLANNING model (lms_d); the true law only SELECTS /
  ACCEPTS candidates (r_inc).  Knife-edge plans = selection effect (keep the candidate whose true rollout happens to land).
  => only the SELECTION law needs converged physics.  TRUE_SUB=n (opt-in, backup results/lfddp_v_dump_rs_pre_truesub.py.bak): the
  true-law object is built from a dt/n copy of the task (same horizon, solref tc floored at 2 x coarse dt) and true_step applies n
  substeps with the control held.  Planning model, control grid (0.05 s), horizon, IP exploration unchanged.  TRUE_SUB and JF_TC
  added to the export-cache key.  Check (scratchpad subtest.py): substepped rollout of LF1 s42 == F2T rollout of the repeated
  controls, max |dx| 6e-12.  Pair with JUDGE_FINE=4 (judge at dt 0.0125 = 2x the substep resolution).
- 12:50 LSUB = cube lift FPJMR (dt 0.05) + TRUE_SUB=2 + JUDGE_FINE=4 + JF_TC + VGUARD, s40-59 (vs LRC 9/20); BSJ = block light-A, same,
  HOLD_K=HELD_SEL=5, s0-19; BSN = BSJ without the judge (does exploration progress honestly?), s0-9.  5 GPUs.
- 13:00 User (13:05): options 1-3 in order, parallelise.  GPU ceiling: pace-grade QOSMaxSubmitJobPerUserLimit (10, shared with other
  projects) and coe-ice MaxGRESRunMinsPerUser -> 5 GPUs (7429086/118/119/120/121).  CPU useless for gripper (76x slower).
- 13:02 Substep arms early: LSUB 0/3 (0.54, 0.11, 0.33), BSJ 0/2 (3.3), BSN 0/5 (2.0-3.3).
- 13:10 OPTION 3, simpler geometry (pace_tasks._simple, backup results/pace_tasks_pre_simple.py.bak) on GripperBlockD30G3Y0:
  E5 = goal 5 cm in from the block's near edge (lateral travel ~10 cm instead of ~20; start metric 1.65 vs 4.6); L = block half as tall
  (top 25 mm); LE5 = both (start 1.46).  Checks: A rests at start (0.1 mm) and at the goal (0.1 mm; the NaN first seen came from my test
  starting the hold clock at its goal value).  + H, HM03, F2T variants.
  Arms (light-A, s0-9): SE5F / SLE5F = LRC recipe (F2T, JUDGE_FINE=2 JF_TC, cap 660, ITER_CAP 2100, HOLD_K 10); SE5S / SLE5S = substep
  recipe (dt 0.05, TRUE_SUB=2, JUDGE_FINE=4, HOLD_K 5).
- OPTION 2 design note (not yet built): LFDDP steps / linearises the LIFTED model at smoothing sig, which sharpens toward the TRUE law at
  dt -- so the gradient signal already targets the dt-0.05 law.  A gradient toward dt-robustness needs the lifted model itself to step
  the finer physics: lifted transcription with n physics substeps per knot (contact forces per substep or held), controls on the 0.05 s
  grid.  Cost ~n x per IP / LFDDP iteration; keeps the 90-knot exploration problem (the 180-knot F2T problem stalls on the block).
- 13:42 OPTION 1 RESULT (TRUE_SUB=2 selection, dt-0.05 grid): LSUB 0/20 robust (partials 0.04-0.3; worse than LRC 9/20), BSJ 0/18 (~3.3),
  BSN 0/8 (best s6 1.44 = cube THROWN onto the block top by 1.0 s with the gripper elsewhere -> throws survive 2 substeps when unjudged).
  OPTION 3 RESULT: E5 / LE5 (shorter carry): SE5F 0/7 (0.69-0.85, start 1.65), SE5S 0/5, SLE5S 0/7 (best s8 0.132 = cube FLICKED onto the
  low block while the gripper tumbles far to the side), SLE5F 0/1; mostly push-to-face.  GIFs 38-44, gallery v5.
- 13:30 OPTION 2 BUILT: scripts/sub_patch.py (LIFT_SUB=n; hooked in plfv_dump.py after the other transcription patches, backup
  results/plfv_dump_pre_subpatch.py.bak).  Planning models only (far_field_margin >= 0, coarse dt): knot = n sub-steps of dt/n, w = [u, cf]
  unchanged (cf held over the sub-steps), consistency cf = mean law force ALONG THE TRUE SUB-STEPS (each sub-step under its own law force
  -> d eq / d cf = I, as the IP requires: the first version, law at held-force sub-states, failed ippas' eq_identity_cols check); contacts
  floored at the coarse tc.  Jacobians finite (scratchpad subpatch_test.py).  Smoke LLS (lift s40-44) runs.
- 13:50 OPTION 2 at scale (LIFT_SUB=2 + TRUE_SUB=2 + JUDGE_FINE=4 + JF_TC + VGUARD): LLS lift s40-59, BLS block light-A s0-9, SLLS LE5 s0-9.
- 14:00 Option 2 runs are compile-bound: XLA "very slow compile" (>5 min per module; the substepped planning graph is ~3x; patches force
  IPPAS_EXPORT='' so every process compiles on its own).  No rows yet at 14:01.  Option 3 late rows: SE5S 0/8 (0.81-0.88), SLE5F 0/6 (s6
  0.146, s0 0.371).
- 14:05 SYNTHESIS for the user (why the block / stack fails): (1) the true law only selects; earlier block progress was selected exploits
  (launch, throw, flick, slide up the face); (2) honest plans stall in the push-to-face minimum in EVERY geometry (centre, edge, low block):
  getting over the edge needs lifting above the block first, which the local cost does not reward; (3) the grasp itself is robust on only
  ~45% of seeds, and every lift failure is a discovery failure (do-nothing).  User approved: (1) a no-push "tray" test, (2) more lift
  exploration budget; (4, free-space goal distance) left for the user to decide (changes the objective).
- 14:15 (1) NO-PUSH START: pace_tasks._flush -> <Task>W: A touching the block face (2 mm at its yawed extent), y = 0 (= goal y): a push
  toward the goal is blocked by the face, every other push raises the cost; no new geometry.  Stable (0.1 mm).  Start metrics: W (centre
  goal) 3.40, E5W 0.85, LE5W 0.66.  WF / WE5F / WLE5F: dt 0.025 F2T recipe (LRC-style: judge, cap 660, ITER_CAP 2100), light-A, s0-9.
  (2) LIFT BUDGET vs LRC 9/20: LRR = + --reexplore 2 --reexplore-mode a (re-explore from zero controls, other curvature weight, when the
  first exploration gets no meaningful true-law response = the do-nothing failure); LRB = --ip-cap-first 1320; ITER_CAP 3000; s40-59.
- 14:41 OPTION 2 FAILED: LLS (lift, LIFT_SUB=2 + TRUE_SUB=2 + judge) 10/10 finished seeds at 0.638 = do nothing; BLS block 0/5 at 3.7-4.2
  (worse than the start ~3.3); SLLS (LE5) 0/5 (0.66-1.48).  The sub-stepped planning model kills discovery even on the lift.  Likely cause:
  held-force dynamics vs the true-sub-step impulse consistency disagree inside a knot -> the lifted model is inconsistent in contact.
  Remaining option-2 processes had ended (holder 7429118 expired).  Not pursued further for now.
- 14:41 Early: LRR (re-explore) 3/5 robust (s41 newly robust vs LRC), LRB (cap 1320) 2/4.  No-push F2T: WF s0/s1 3.25/3.37 (start 3.40),
  WE5F s0 0.81 (start 0.85) = almost no movement (F2T block exploration freezes as before).
- 14:45 No-push on the dt-0.05 grid + TRUE_SUB=2 selection: WS (centre), WE5S, WLE5S + judge (JUDGE_FINE=4), WE5N = WE5S without the judge
  (does exploration find grasp-and-lift on the no-push task at all?); light-A, s0-9.
- 15:26 FIRST ROBUST ELEVATED PLACEMENTS: WLE5F (no-push start + low block + edge goal, dt 0.025 F2T recipe) s2 0.0023 -> 0.0070 at dt/2,
  s3 0.0001 -> 0.0033 (ROBUST, finejudge FJ_TC held K10); s1 0.010 -> 0.066 (near).  audit: SOLVED-HELD s2 s3, SOLVED-PERSIST s1; CLEAN s1
  s3 (s2 penetration 6.8 mm); peak cube speed 0.33-0.57 m/s.  GIFs 45-51: real grasp (0.7 s) -> lift -> place on the low block (1.35 s)
  -> hold.  WE5F (5 cm block): 0/8, s1 0.031/0.028 near; typical = grasps but stays pressed against the 5 cm face (cannot lift over the
  edge).  WF (centre goal): 0/9, no movement.  Coarse-grid no-push (TRUE_SUB): WS 0/6, WE5S 0/5, WE5N (no judge) 0/4, WLE5S 0/3 (0.21-0.56).
  => with the push minimum removed the solver finds REAL grasps; over a 2.5 cm edge it completes the placement, over 5 cm not yet.
  Lift budget: LRR (re-explore) 7/14 robust, LRB (cap 1320) 5/16; the do-nothing seeds (40 47 48 50 55) fail in all three -> no clear gain.
- 15:35 Gallery v6.  Scaling WLE5F to s10-29 (4 procs) for a solve rate.
- 15:58 EDGE-HEIGHT: pace_tasks._height -> GripperBlockD30G3Y0K38W (block top 37.5 mm, goal 5 cm in from the edge, no-push start; stable, start 0.74).  WK38F = WLE5F recipe, s0-9 (2 procs).  Coarse-grid no-push arms final: WS 0/9, WE5S 0/9, WE5N 0/7, WLE5S 0/6.
- 16:22 WLE5F 4/19 robust (s2 s3 s16 s27; s11 0.038 near; most others partial 0.13-0.33). WK38F (37.5 mm block) s0 0.0094 robust (1/2 so far). Lift budget FINAL: LRR 9/20, LRB 7/20 vs LRC 9/20 -> no gain, same do-nothing seeds; dropped.
- 16:30 WLE5F FINAL s0-28 (24 rows): 4/24 robust (s2 s3 s16 s27; finejudge FJ_TC: s16 0.0003 -> 0.0018, s27 0.0021 -> 0.0061), s11 0.020 ->
  0.031 near; classes NONE 5, SOLVED-PERSIST 3, SOLVED-HELD 4, PUSH 11, CARRY 1.  WK38F (37.5 mm block) s0 robust 0.0055 -> 0.0072 (1/3 so far).
  Penetration (A vs block, audit): solves 2.8-7.1 mm, push-to-face plans 10.6-12.9 mm, all at 0.15-0.68 m/s -> compression of the soft
  contact model (tc 0.1 s) under the grip / sustained press, NOT the earlier one-step tunnelling (40-58 mm).  CLEAN (<= 5 mm): s1, s3 only.
  Typical failure (GIF 56): grasps but keeps the cube pressed against the face; partial (GIF 55): holds at the face ~3 s, lifts only at the end.
  GIFs 52-57, gallery v7.  Replacement holders 7438674/75 (coe-ice, 4 h) queued; pace-grade at its submit limit.
- 16:40 WLE5F final 4/29 robust (+ s22 0.034, s11 0.038 near).  WK38F 1/7 robust (s0), near s6 0.020, s8 0.038.  Holder 7438674 started: WK38F s10-19, WLE5F s30-39.
- 18:00 WK38F FINAL 1/20 robust (s0); near s9 0.0115, s19 0.0111, s6 0.020, s8 0.038.  WLE5F s30-38: 0 new -> 4/38 robust.  Near-misses all have plan-model terminal metric ~0.0002 but true-law 0.011-0.067 = plan/true model mismatch, not search.  Launched from-us polish (same recipe, --from-us the stored plan) on 7438675: WK38P s6,8,9,19; WLE5P s1,11,22,38.
- 18:50 Polish (--from-us stored plan, same recipe): WK38P s19 0.0111 -> 0.0098 (robust in-loop, 1 cycle); s6 0.0192, s8 0.0373, s9 0.0115 unchanged; WLE5P s1 0.067 -> 0.028, s38 0.077 -> 0.031, s11/s22 unchanged; 0 conversions on WLE5F.  METRIC DISCREPANCY: finejudge (CPU, FJ_TC, HELD_K 10) on the SAME stored controls gives WK38F s6 0.0019->0.0089, s9 0.0039->0.0089, s19 0.0004->0.0056 ROBUST (in-loop rows 0.0195 / 0.0115 / 0.0111); WLE5F s22 0.0138->0.0170 (row 0.034).  The in-loop (GPU) dt/2 rollout is consistently 3-20 mm worse; cause not resolved (not the stored controls: us = us_work = us_r0).  Counts: in-loop WK38F 1/20 (+s19 polished = 2), offline 4/20.  GIFs 58-59, gallery v8.
- 19:40 JUDGE DISCREPANCY RESOLVED (no bug, no GPU/CPU difference): fpj_range(_x).sh sets HELD_ROBOT=1, so the in-loop key (coarse and dt/2) = held cube metric + sum_j c_j qvel_j^2 over the actuated joints (c 1 slide, 0.1 hinge) = 'robot at rest'; finejudge scores the cube only.  scripts/fj_robot.py recomputes both on CPU: the +robot values reproduce every c.jsonl row (WK38F s0-19, WLE5F s0-38) to 4 decimals.  Results/robust/recount_robot_term.txt.  COUNTS: cube-only robust (max coarse, dt/2 < 0.01) WK38F 4/20 (s0 s6 s9 s19), WLE5F 4/39 (s2 s3 s16 s27); strict (cube + robot at rest) WK38F 1/20 (2 with the s19 polish), WLE5F 4/39.  The WK38F near-misses are placements held while the gripper still moves (robot term 0.002-0.011), not placement errors.
- 19:55 USER: report CUBE-ONLY success (held cube metric at dt and dt/2 < 0.01; no robot-at-rest term).  From now on runs use HELD_ROBOT=0 (in-loop key = cube only; planning objective incl. HOLD_ROBOT unchanged).  Launched CK38 (3.75 cm, s20-39, 4 procs) and CLE5 (2.5 cm, s0-9 paired rerun vs WLE5F cube-only 2/10) on 7438674/75; holders 7442645/46 (coe-ice 4 h) submitted.
- 20:05 Holder 7442645: CK38H (HOLD_ROBOT=0 in the planning hold cost) and CK38K (HOLD_K=5 planning hold window, HELD_SEL 10 judge) on 3.75 cm s0-9; cube-only baseline (WK38F rows rescored) s0-9 = 3/10 (s0 s6 s9).
- 20:40 CK38 (cube-only judge, new seeds) 0/9 so far (s30 0.0119, s25 0.040); CLE5 rerun 0/4 so far; ~15-19 min/seed with 3-4 procs per GPU.  Holder 7442646 up: CK38H/CK38K extended to s10-19.  (Lift rescore with a K=10 window is not comparable: the lift rows use the terminal metric.)
- 20:35 CUBE-ONLY RESULTS: CK38 (3.75 cm, s20-39) 2/20 robust (s24 0.0099, s28 0.0054; s30 0.012 near) -> 3.75 cm total 6/40 (s0-19 rescored 4/20).  CLE5 (2.5 cm s0-9 rerun, cube-only judge) 1/10 (s4 new; s2 s3 lost) vs 2/10 before = neutral, outcomes seed-chaotic.  CK38H (HOLD_ROBOT=0) 0/6, CK38K (HOLD_K=5) 0/7, both lose baseline s0 s6 (CK38K mostly ~0.7 = no motion) -> s10-19 extensions cancelled.  NOTE: --vcycle 10 and --lpec 6 are already in the V15 default flags, but fast.sh quick sets LPEC_MAXR=0 (LPEC rounds skipped).  Launched CK38L = KEEP_LPEC=1 (LPEC rounds on), cube-only judge, 3.75 cm s0-19 on 7442646.
- 21:00 USER: diagnostic + item 2 in parallel.  ice_patch.py: ICE_GEOMS=name,... (default table; backup .pre_geoms).  CK38I (ICE_MU 0.1, ICE_GEOMS=cubeB) and CK38IT (ICE_GEOMS=table,cubeB), cube-only judge, 3.75 cm s0-19 on 7442645 + 7444546 (CK38H/K s0-9 cancelled: 0/14).  scripts/diag_face.py (face forces, friction saturation; probes (a) block mu 0.05 same controls, (b) wrist +Dz from first gripped step) on WK38F s0-19 (CPU, results/robust/diag_face_*.txt).
- 22:10 DIAGNOSTIC (WK38F s0-19, diag_face / diag_squeeze / diag_tilt, results/robust/diag_*.txt): (1) A-B contact force 0 at every sampled step in every plan -> no face jam; (2) slippery face (mu 0.05, same controls) rescues none; (3) failures = cube gripped 120-170 steps but never lifted (A bottom 21-35 mm below the top), pad forces 0-3 N, intermittent; wrist raise drops it; squeeze 5-10 mm + raise rescues 1/9 (s7).  (4) Pinch-rotation hypothesis (A collision = 8 corner spheres + inscribed r 25 mm sphere, sphere pads, condim 3, no torsional friction) NOT supported as the discriminator: the solved plans rotate the cube 90-96 deg in the grasp (s0 s9 s19; s6 48 -> 2) as much as the partial failures; the low-tilt failures (s7 s12 s14 s18) never lift.  Caveat: solves exploit free pivoting about the pinch axis.  ARMS so far: CK38L (LPEC on) 3/12 (s0 s3 s13; s3 s13 new), CK38I (ice block) 2/17 (s9 s17), CK38IT (ice block+table) 0/17.
- 22:40 FAIL-FAST SCREEN (USER: test items 1 (jaw effort scaling) and 2 (light planning cube) fail-fast).  fpj_range_x.sh: --effort-amax ${EFF_AMAX:-0.1} (backup .pre_eff).  3.75 cm s0-7, ITER_CAP 700 (~first exploration), cube-only judge, LPEC off: FB baseline (jaw effort x110.7), FE3 (amax 0.3, x36.9), FE1 (1.0, x11.1), FE0 (off, x1), FP (PLAN_MODEL='' = full-mass planning cube, x110.7) on 7444545/46.  Score: scripts/failfast.py (robust / lifted above the top / ends on the block).  Advance only an arm that clearly beats FB.  CK38I final 2/18, CK38IT 0/17 (stopped).  CK38L (LPEC) 4/15 so far (s0 s3 s8 s13) vs baseline 2/15 on the same seeds.
- 22:58 CK38L (LPEC on) FINAL 5/20 (s0 s3 s8 s9 s13; s19 0.017) vs cube-only baseline WK38F 4/20 (s0 s6 s9 s19) -> +1, within noise.  Screen: FE3 0/7 (none near), FP (full-mass planning cube) 1/7 (s6 0.0023; s4 0.095).  Holder 7444545 (ice-gpu H100) ran ~10x slow (node load 28 on 12 cpus, GPU 0%): FB/FE0/FE1 moved to 7444546.
- 23:45 SCREEN RESULT (s0-7, ITER_CAP 700; robust / lifted / ends on block / near<0.05): FB baseline (x110) 0/4/3/1; FE3 (x37) 0/1/3/0; FE1 (x11) 0/4/4/3 (s0 s4 0.025, s7 0.028); FE0 (off) 0/0/0/0 = jaw collapse returns (scaling is needed); FP (full-mass planning cube) 1/2/4/1 (s6 0.002).  Rule (+2 lifted or solved) passed by none; FE1 borderline (3 near-solves vs 1, non-monotone sweep x110 ok / x37 worse / x11 better / x1 dead -> likely noise).  DROP FE3, FE0, FP.  One confirmatory full run: CLE1 = EFF_AMAX 1.0 + LPEC, full budget, s0-7 vs CK38L s0-7 2/8 (s0 s3), on 7444545 (node slow earlier; 2 procs).  Holder 7448459 pending (GRES minutes).
- 00:30 CLE1 (jaw effort x11 + LPEC, full budget) s0-7: 2/8 (s0 s4; s2 0.038) vs CK38L (LPEC only) s0-7 2/8 (s0 s3) -> no gain; jaw-effort idea DROPPED.  Status: 3.75 cm cube-only rate ~20-25% (baseline 4/20, LPEC 5/20); nothing tried tonight (cube-only judge, hold objective x2, LPEC, ice block/table, jaw effort sweep, full-mass planning cube) beats noise.  Idle holders 7444545 / pending 7448459 cancelled.
