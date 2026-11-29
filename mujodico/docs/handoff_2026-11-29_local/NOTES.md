# Local session 2026-11-29 (new workstation, user away ~8 h): proposals 1-5 on cube stack and Allegro bar lift

Starting point: handoff_2026-11-28_r3/NOTES.md ("Where things stand").  Proposals (from the session's analysis):
1. Gravity-axis-free planning object (aniso damping: x, y, rotations damped, z free, weight unchanged) in the early stage.
2. Servo-force effort instead of posture effort (R applied to the servo error u + q0 - q - kv/kp qdot).
3. Wider hold window (HOLD_K sweep) with 2.
4. Interaction (squeeze x lift) probe at real straddle / near-pinch states; negative-curvature escape only if it passes.
5. Diagnostics + statistics hygiene (straddle-loss profile, intermediate metrics, paired seeds, n).

## Summary (read this first; details and numbers in the Log below)
| proposal | verdict | evidence |
|---|---|---|
| 1 aniso planning object (Aniso1000) | NEGATIVE (stack + Allegro) | stack census PUSH 2/2 (s1 = the KHCLF carry seed), early-switch full runs push-level; Allegro ABAN 0/6 (bar stays put, thumb never closes) |
| 2 servo-force effort (FEFF) | Allegro: POSITIVE mechanism, promising rate; cube: NEGATIVE | FEFF alone doubles thumb acquisition / pinches but 1/10 (press dead zone returns); FEFF + slack deadband = **ABRFS 19/31 held vs same-machine ABRRS 10/31, McNemar p 0.035** (fresh seeds 10-31 alone: 11/21 vs 7/21, p 0.29); every ABRFS pinch but one lifts 70-80 mm.  Gripper: census NONE 4/4, restart PUSH |
| 3 hold window HOLD_K 15 | see Log (ABRFS15 runs at the end of the session) | |
| 4 squeeze x lift probe -> curvature escape | NOT SUPPORTED, escape not built | Allegro joint descent 1/6 (rough J); cube straddles are not dynamically consistent |
| 5 diagnostics / stats | done; produced the best stack result | LFDDP turns the one reproducible carry hand-off into a drag; restarting from that carry with the held yaw-mod-90 goal (+ FEFF) gives 0.097 and, after a second restart, **0.0109 = first physically stacked cube** (A on B, 9 mm off, 16 deg; one seed) |
New scripts / patches (all opt-in): loc_tasks.py (Aniso models), feff_patch.py (FEFF=1, test_feff.py), pipe.sh (census -> held
restart), probe_{allegro,cube}.py, pinch_stats.py, stats.py (Wilson + McNemar), classify_loc.py, qworker.sh, memguard.sh.
Recommended next: (a) ABRFS vs ABRRS on ~40 more paired seeds (GPU, 1 job at a time); (b) for Allegro, the remaining misses
are no-pinch seeds (thumb 20-58 mm away) -- the thumb floor did not fix them (0/3); (c) for the stack, the restart-from-carry +
held SymH goal works but needs carry hand-offs (1/9 seeds here): raising the carry rate of the first exploration is the
bottleneck; (d) the SymH (yaw mod 90) goal should be the stack's task definition -- the literal yaw goal penalises a
physically identical stack.

## Machine / setup
- Workstation: 20 cores, 62 GB RAM (SHARED with other projects' jobs, ~26 GB used by them), RTX 5070 Ti 16 GB, disk ~17 GB free.
- venv rebuilt from env/requirements_pace_2026-11-29.txt (jax 0.11.2 + CUDA 13 plugin works on the 5070 Ti); relocate.sh run.
- Claude memory notes copied into the Claude Code memory folder.
- Scripts in scripts/: census_khclf.sh (KHCLF census line, env overrides), allegro_abrrs.sh (ABRRS line, env overrides),
  qworker.sh (local pull queue; lines are shell commands), loc_tasks.py (Aniso planning models), feff_patch.py (FEFF=1).
- Shared-code edits (opt-in only; backup results/plfv_dump_pre_local.py.bak): plfv_dump.py imports loc_tasks and applies
  feff_patch when FEFF=1.
- Results: results/cpu (cube, JAX_PLATFORMS=cpu), results/gpu (Allegro).  Queues results/{cpu,gpu}/queue.txt (+ .started / .done).

## Log
- 02:17-02:30 setup done; first runs compiling (cold XLA cache; the machine is shared: load 35 on 20 cores, ~16 GB free RAM).
  Workers: scripts/qworker.sh caps running processes by pgrep count (results/{cpu,gpu}/queue.txt.slots = 3 / 2).
  NOTE: `pkill -f qworker.sh` from a Claude shell kills the shell itself (its command line matches); use `pgrep -f "qworke[r]"`.
- 02:31 PROPOSAL 4, Allegro half (scripts/probe_allegro.py, results/probe/allegro_absr.txt): ABSR no-pinch misses s0, 2, 3,
  7, 12, 19, from k0 = N - 30: grid thumb-close (fraction a of the move to the gap-minimising thumb configuration, which
  reaches the bar in 4/6) x wrist-z raise (0-80 mm, ramped).  True-law task cost J:
  | seed | thumb axis best dJ | wrist axis best dJ | joint best dJ | J0 |
  |---|---|---|---|---|
  | 0 | +52 | +22 | +1.7 | 71 |  2 | +0.9 | +6.1 | +3.2 | 70 |  3 | +0.4 | +1.7 | +1.9 | 70 |
  | 7 | +0.2 | +1.2 | +3.1 | 72 |  12 | +0.06 | +3.4 | **-14.5** | 70 |  19 | +20 | +3.0 | +1.8 | 71 |
  Both axes alone are flat or uphill everywhere (as predicted), but the joint move descends in only 1/6; the J surface
  is rough (spikes of +100..+2700 at single grid points, the bar knocked / flipped onto its side: z -21.9 mm), not a
  clean saddle.  So at these misses there is no reliable 2-D descent direction for a curvature step to find; the
  missing piece is a coordinated multi-finger re-placement, not a single negative-curvature direction.  Reading:
  proposal 4's escape step is NOT supported on Allegro (cube half pending the census dumps).
- 02:46 MEMORY: the machine hit ~1 GB free (a peer session on this machine flagged it). Each solver process grows to 7.5-9.7 GB
  (Allegro GPU processes too, host RAM).  Killed the ABRRS s5 repro and KAD s1 (re-queued); slots now cpu 2 / gpu 1; every
  new job runs under `systemd-run --user --scope -p MemoryMax=11G -p MemorySwapMax=0` (qworker.sh, MEMMAX).  Do not exceed
  3 concurrent solver processes on this machine while the other project's jobs run.
- 02:47 PROPOSAL 1, first census seed (CS_KAD1000 = KHCLF line with PLAN_MODEL=GripperCubeStackAniso1000; CS_KAD1000N = same
  without the 0.5 N force cap).  ~19 min / census seed incl. compile.  s0: KAD PUSH (true rollout shoves A 111 mm), KADN NONE.
  Profile (an_geo --prof 0, KAD): a perfect straddle at it 35 (pads on F+y / F-y, opp 1.00, gaps 1-4 mm), then the jaws
  walk to adjacent faces F+y / F+x and close to 3-4 mm (edge pinch), planned cube dz stays 0.6-1.5 mm for all of stage 1;
  planned cost p 5.29 -> 5.18 over 320 its (flat, as with the x100 heavy model), true r of the read-outs 5.3 -> 8.0.
  So with a TRUE-weight z the straddle still does not get closed and lifted inside the lifted-IP exploration: the IP
  exploration never performs the squeeze-and-lift itself (in cube lift that is always LFDDP's job after the hand-off), and
  the straddle is not handed off because its true rollout does not improve.  It is visited early (it 25-35, KHCLF 45-85) and
  lost to drift by the stage switch at 320.  Dropped KADN (worse on s0).
  FALLBACK 1b queued (front of the CPU queue): switch EARLY -- BLUR_SCHED=1:80:30, --ip-cap-first 90 (stage 1 80 its, 30 its of
  true model, then the hand-off to LFDDP) with the heavy (CS_KH80) and the aniso (CS_KAD80) stage-1 model, s0-5.
  scripts/full_khclf.sh = the same line as a full run (rows c.jsonl).
- 02:52 BUG (setup): the V15 flags include `--lpec 6` (Gurobi MILP in the LPEC rounds), contrary to TRANSFER.md; pace_env.sh
  pointed GRB_LICENSE_FILE at the PACE path, so ABAN s0 crashed at its first LPEC round (census lines stop before LPEC and
  are unaffected).  Fixed: pace_env.sh now defaults to ~/gurobi.lic (full license, tested with 3000 binaries; backup
  results/pace_env_pre_local.sh.bak).  ABAN 0:2 / 2:4 re-queued (crashed log in results/gpu/logs_crashed).
- 03:00 CS_KAD1000 s1: PUSH (KHCLF s1 = the CARRY seed).  Aniso long stage 0/2 grasp hand-offs (PUSH 2) -> worse than heavy
  so far; remaining long-stage seeds cut to s2-5.  The early-switch arms (KH80 / KAD80, full runs) are the live test.
- 03:05 PROPOSAL 4, cube half (scripts/probe_cube.py on the CS_KAD1000 straddle iterates s0 it 25, s1 it 40): the straddle
  exists only in the lifted IP iterate; the TRUE rollout of that iterate's controls does not reproduce it (s0: jaws 29-35 mm
  open at the straddle stage, A never lifts anywhere on the jaw-close x wrist-raise grid, |dJ| < 9 of 689; s1: the rollout
  pushes A, J0 858, the best grid point lowers J by 88 without lifting, lift <= 18 mm).  So the probe cannot even be posed
  at a true-law straddle from these dumps; there is no evidence of a usable squeeze x lift descent direction.
  VERDICT on proposal 4: not supported on either task (Allegro: joint descent 1/6, rough J; cube: straddles are not
  dynamically consistent).  The negative-curvature escape step is NOT built.
- 02:58 ABAN s0 (Allegro, aniso bar stage 1, no mass ramp, else ABRRS): miss 0.617 (= no lift).
- 03:10 ABAN s0, s1 misses (0.617, 0.609).  fail_allegro.py: the aniso bar stays put (moved 4-5 mm vs 3-12 mm ABRRS) and
  ff/mf/rf touch for 64 steps, but the thumb ends 37-46 mm away (ABRRS s0 / s1: 23 / 62 mm) -> the same thumb-acquisition
  failure; the aniso bar fixes the push/shove side (as intended) but not the last contact.  Trimmed ABAN to s4-5, s8-9
  (ABRRS solved s5, s8) and moved on to proposal 2 (ABRF), whose posture->force change targets the thumb directly.
- 03:15 scripts/test_feff.py: feff_patch stage cost - base == hand computation to 1e-6 at k 0 / 30 / 60 of the ABSR s4 plan.
  On that plan the effort term falls ~10x mid-grasp (posture 0.0069 -> force part 0.0006 at k 30): holding a closed hand is
  nearly free, pressing is not.  (Finger servos have no kv bias term; the wrist kv/kp = 0.1.)
- 03:20 KH80 s0 / KAD80 s0 (full runs, stage 1 = 80 its heavy / aniso, 30 its true, then LFDDP etc.): misses 0.942 / 0.981,
  classify: PUSH (A shoved 318 / 288 mm, never held), like KHCLF s0 (1.047).  Trimmed KH80 / KAD80 to s0-3; long-stage
  aniso census moved behind the proposal-2 cube census (CS_KHF = KHCLF + FEFF=1 on the wrist actuators 0-5).
- 03:35 ABAN s0-5: 0/6 (all ~0.61 = bar never lifted), incl. s5 where ABRRS holds.  Proposal 1 on Allegro: NEGATIVE.  The mass
  ramp (x100 -> x10 -> true) is better than the aniso bar for Allegro; the aniso bar only stops the bar from being shoved,
  the thumb still never closes.  Remaining ABAN line dropped.
- 03:50 KH80 / KAD80 s1-3 were OOM-killed by the 11 GB scope cap (full runs grow past 11 GB in the LPEC rounds; run_dump's
  grep still exits 0, so check `journalctl --user | grep oom` and the rows, not rc).  At the kill (after LPEC round 1) their
  best true metric was 0.53 / 1.15 / 0.42 (KH80 s1-3) and 0.56 / 0.41 / 0.44 (KAD80): push-level (push plans end at
  0.40-0.56; KHCLF s1 full 0.283).  Not re-run.  Caps now per queue (<queue>.memmax): cpu 16G, gpu 12G.
  VERDICT on proposal 1 (gravity-axis-free planning object): NEGATIVE on both tasks.  Stack: census 0/2 grasp hand-offs
  (PUSH 2; no-cap variant NONE 2), early-switch full runs PUSH s0 and push-level s1-3.  Allegro: 0/6.  Mechanism: making the
  lift valuable in the stage-1 model does not matter because the lifted-IP exploration never performs a squeeze-and-lift
  itself; the straddles it visits are not dynamically consistent (probe_cube), and once the true model takes over, the
  push basin wins again.
- 04:00 PROPOSAL 5 (diagnostics), what happens to a CARRY hand-off in a full run (PACE KHCLF s1 row + plan, classify_loc.py):
  hand-off at IP it 395 with true metric 2.65 (A held and carried 142 mm); LFDDP reaches 0.307 within ~60 iterations, then
  7 fidelity cycles + 3 LPEC rounds (rejected, 100-120 s each) never go below 0.283.  The final plan classifies PUSH (both
  jaws on A for 5 steps, airborne 5, then A slid 229 mm; at-T metric 0.283 is transient: held 3.88).  So even the best
  stack hand-off ever seen is converted by LFDDP's local descent into a DRAG: from a held A, sliding it along the table
  toward B lowers the true cost faster than lifting it above B's top (5 cm of z = 4% of the metric).  The stack needs
  P(carry hand-off) ~0.2 x P(carry survives LFDDP) ~0 -- the second factor is the real blocker.
- 04:00 CS_KHF (KHCLF + FEFF on the wrist) s0, s1: NONE, NONE (straddle ever 2/2, at end 0).  Local control CS_KHCLF s1, s5
  queued (CPU results differ across machines; the PACE CARRY seeds must be re-checked here before comparing).
- 04:00 ABRF 0:2 (Allegro + FEFF) was OOM-killed at 03:49 by the 11 GB scope cap as well (Allegro processes also pass 11 GB);
  re-queued.  Caps raised to 16G for both queues; running scopes raised live with
  `systemctl --user set-property --runtime run-<id>.scope MemoryMax=16G` (scope id from /proc/<pid>/cgroup).
  Early sign: ABRF s2 (ABRRS s2 miss) has a true-law incumbent 0.0043 at LFDDP it 48.
- 04:05 ABRF s2 SOLVED and HELD (row true_goal 0.0017 on the held metric; persist_generic: metric@T 0.0011, held 0.0011,
  persist 0.0011).  ABRRS s2 (PACE) missed.  CS_KHF census s0-3: NONE 4 (cube: force effort on the wrist does not create
  grasp hand-offs).  Re-balanced: cpu slots 1, gpu slots 2; queued a LOCAL ABRRS baseline (label ABRRSL, s0-9) for a paired
  same-machine comparison with ABRF.
- 04:20 Local control CS_KHCLF s1: CARRY, hand-off it 395, metric 2.655 -- identical to PACE.  So the KHCLF census line IS
  reproducible across machines; CS_KAD1000 s1 (PUSH) and CS_KHF s1 (NONE) are genuine losses of the one reproducible carry.
  ABRF s3 miss (0.609).
- 04:25 FALLBACK 5b (stack transport from the solver's OWN carry): results/cpu/handoff/CARRY_1.npz = the CS_KHCLF s1 hand-off
  controls (true rollout: CARRY, metric 2.655).  Full solves restarted from it with --from-us (first exploration = coarse
  excursion from that plan, then LFDDP / cycles / LPEC as usual):
    FU0 baseline flags; FU1 GripperCubeStackSymH (yaw mod 90 + held goal + robot rest + held selection);
    FU3 FEFF=1 (all actuators); FU2 FU1 + FEFF.   Question: which, if any, keeps the carry instead of turning it into a drag?
- 04:30 Local CS_KHCLF s5: PUSH (hand-off it 415, metric 3.90, A held 71 steps but airborne 2) -- PACE gave CARRY: s5 is NOT
  reproducible across machines (s1 is).  KHCLF census seeds are thus partly node-dependent.  CARRY_5.npz saved anyway (a
  71-step grip) and FU0 / FU1 queued for s5.  ABRF s0 miss (0.608).  cpu slots 2 (4 jobs total; peer session informed).
- 04:32 scripts/memguard.sh running: MemAvailable < 6 GB -> cpu slots 1; < 3 GB -> kill the youngest cube solver (logged in
  results/memguard.log; NOT re-queued automatically -- check the log).  Agreed with the other session on this machine
  (its Allegro worker peaks ~12 GB until ~05:00).
- 04:20 Other session finished (memory / GPU free).  Its note: two concurrent GPU processes caused CUDA illegal-memory-access
  crashes on this machine -> gpu slots back to 1 (no such error seen in my logs so far).  Memory per job here: full cube runs
  11-15 GB (FEFF run 15 GB), Allegro 6-9 GB.
- ABRF so far: s2 HELD; s4 near (0.0095 at T, held 0.055); s0, 1, 3, 5 miss (s5 is an ABRRS held seed).
- 04:40 PROPOSAL 2 on Allegro, ABRF (= ABRRS with the slack deadband replaced by FEFF=1, all 22 actuators) s0-8: 1/9 held
  (s2), s4 near (0.0095 at T, held 0.055); ABRRS (PACE) 2/10.  Mechanism read-outs (scripts/pinch_stats.py, fail_allegro.py):
  | | thumb reaches the bar (min gap <= 0.1 mm) | pinch (thumb AND a finger < 2 mm) | median first-pinch step | lifted |
  |---|---|---|---|---|
  | ABRF s0-8 | 6/9 (s0, 2, 3, 4, 5, 8) | 6/9 | 17 of 75 | 2 (s2 80 mm held, s4 72 mm) |
  | ABRRS s0-9 | 2/10 (+ s3 4.5 mm) | 4/10 | 15 | 3 (s5, s8 80 mm, s4 65 mm) |
  So posture -> force effort DOES fix thumb acquisition (the predicted mechanism: the thumb is no longer charged for being
  away from home), roughly 2x more pinches, at the same timing.  But the new pinches are mostly not load-bearing:
  s3 / s8 pinch for 49 / 47 steps and s0 / s5 for 13 / 27 steps without lifting.  cf2_allegro (slow wrist raise 80-94 mm from
  the plan's pinch, finger commands held): s3 from k 45 lifts 52 mm and HOLDS; s8 (k 25 / 40), s0 (k 14 / 20), s5 (k 22 / 35):
  bar stays (0.1 mm) or is knocked over (-22 mm).  Net: the bottleneck moves from "thumb never closes" to "the closed hand
  is not a force-closure grasp".  Solve rate unchanged within noise (1/9 vs 2/10).
  Why the extra pinches do not lift (hypothesis): ABRF dropped the slack deadband (SLACK_W=0), and FEFF barely charges a wrist
  PRESS (wrist kp 400: a 10 N press is a 25 mm servo error, R 1e-2 x 6e-4 ~ 6e-6 per step, vs slack 1e-3 x (10-3)^2 = 0.05),
  so the servo dead zone of round 3 is back (s3 / s8 pinch ~50 steps, no lift).  Queued ABRFS = FEFF + slack deadband (s0-9)
  ahead of the local ABRRS baseline.
- 04:55 ABRF s9: miss 0.0177 (0.012 at T).  ABRF FINAL s0-9: 1/10 held (s2), near misses s4 (0.0095 at T) and s9 (0.012).
- 04:55 FALLBACK 5b results, seed 1 (restart from the solver's own carry, CARRY_1.npz):
    FU0 (baseline flags): 0.277, class CARRY (jaws on A 58 steps, held+airborne 11, max lift 48 mm) but transient (held 2.80).
    FU3 (FEFF all actuators): 0.391, PUSH (worse).
  So with the carry as the START, the baseline solver keeps carrying (unlike the original KHCLF s1 run, where the carry came
  out of the first exploration and LFDDP turned it into a drag) but still does not place: same metric (0.28) as before.
  FEFF hurts the cube in both settings (census NONE 4/4, restart PUSH) -> do not use FEFF on the gripper.
- 04:55 Workers re-split by label: CPU worker also runs Allegro lines whose label ends in 'C' (JAX_PLATFORMS=cpu); the hold-
  window arm moved to CPU as ABRRS15C (HOLD_K=15).  Dropped CS_KHF s4-5 (NONE 4/4).
- 05:05 FU2 (restart from CARRY_1 on GripperCubeStackSymH = yaw mod 90 + held goal + robot rest + held selection, + FEFF all
  actuators): 0.097 at T, held 0.128, PERSISTS (0.098), class CARRY (jaws on A 73 steps, held+airborne 13, lift 51 mm, A
  pushed only 81 mm).  BEST FULL-STACK PLAN EVER (still a miss: success < 0.01).  Same seed re-judged on the SymH metric:
  KHCLF full 0.668, FU0 0.393, FU3 0.752, FU2 0.097.  FU1 (SymH held, no FEFF) pending -> separates goal vs FEFF.
  FALLBACK 5c queued: scripts/pipe.sh = (A) KHCLF census hand-off -> (B) FU2-type restart (label PIPE), seeds 5, 0, 2, 3, 4, 6, 7
  (interleaved with the CPU hold-window Allegro arm ABRRS15C).
- 05:10 ABRFS s0 SOLVED + HELD (0.0042 row; persist_generic metric@T 0.0016, held 0.0022, persist 0.0016); ABRRS / ABRF s0 missed.
- 05:15 FU1 s1 (restart from CARRY_1, SymH held goal, NO FEFF): 0.0975 at T, held 0.144, persist 0.880, CARRY (jaws 66 steps,
  held+air 15).  vs FU2 (same + FEFF): 0.097 / 0.128 / 0.098.  -> the held + yaw-mod-90 goal gives most of the gain from the
  carry (SymH metric 0.393 -> 0.098); FEFF adds persistence (the final state stays put).  FU0 s5 (restart from the s5
  71-step grip, baseline flags): 0.789 miss.
- 05:15 ABRFS s0-3: 3/4 solved (s0, s2, s3; s1 miss).  ABRRS (PACE) on s0-3: 0/4; ABRF 1/4.
- 05:40 *** ABRFS (ABRRS + FEFF=1 on all actuators, slack deadband kept) s0-7: 6/8 SOLVED AND HELD *** (s0, 2, 3, 5, 6, 7;
  s4 near: 0.0099 at T / held 0.0145; s1 miss).  persist_generic on every solve: metric@T 0.0000-0.0020, held <= 0.0022,
  persist <= 0.0032 (the last command held 5 more steps keeps the bar at the goal).  Same seeds: ABRRS (PACE) 1/8 (s5; 2/10
  over s0-9 with s8), ABRF (FEFF without slack) 1/8.  Mechanism: FEFF fixes the thumb acquisition (posture
  cost no longer taxes a closed thumb), the slack deadband removes the wrist press dead zone, and the two together convert
  the pinch into a held lift.  Unseen seeds 10-19 (ABRFS and a local ABRRS baseline, paired) queued.
- 05:55 ABRFS FINAL s0-9: 8/10 SOLVED AND HELD (s0, 2, 3, 5, 6, 7, 8, 9; s4 near; s1 miss); every solve persists (persist <= 0.0032).
  scripts/stats.py (Wilson 95% CI, exact McNemar on shared seeds):
    ABRFS 8/10 [0.49, 0.94] | ABRRS (PACE) 2/10 [0.06, 0.51] | ABRF 1/10 | ABAN 0/6
    ABRFS vs ABRRS: ABRFS-only 6, ABRRS-only 0, p = 0.031;  ABRFS vs ABRF: 7 / 0, p = 0.016.
  Caveat: ABRRS ran on PACE; the local ABRRS repeat (ABRRSL) and the unseen seeds 10-19 (both arms) are next on the GPU.
- 05:42 PIPE (census hand-off -> SymH held + FEFF restart) s5 0.364, s0 0.540 (hand-offs were PUSH / grip-drag, not a
  carry): the restart only helps when the hand-off already carries.  Pipes s4, 6, 7 dropped; s2, s3 running.
  (NOTE: log timestamps above 04:30 were written ~15 min ahead of the wall clock; from here on they are `date`.)
- 06:36 ABRFS unseen seeds 10-13: 1/4 (s11); local ABRRS (ABRRSL) s10-11: 1/2 (s11); ABRRSL s0-1 0/2 (s0 transient).
  pinch_stats on ABRFS s0-13: pinch 11/14, and 10 of the 11 pinching plans lift 70-80 mm (s10 pinches, no lift).  Every other
  miss (s1, s12, s13) never pinches: thumb ends 20-58 mm away.  => with FEFF + slack the CONVERSION problem is solved; what
  remains is thumb discovery on some seeds.  Queued ABRFSEC = ABRFS + exploration-only thumb effort floor
  (--effort-amin 0.3 --effort-act 18,19,20,21, round-3 fix B) on the no-pinch seeds 1, 12, 13 (CPU) as a mechanism check.
- 06:58 *** FU2B (second restart, from the FU2 plan, same SymH held + FEFF settings): SymH metric 0.0109 at T, held 0.0251,
  persist 0.0109 -- a near-solve (threshold 0.01) and the FIRST PHYSICALLY STACKED CUBE in any run: final A within 1 mm of its
  goal position, resting on B (A-B offset 9.0 / 0.1 / 50.4 mm vs goal 0 / 0 / 50), A-B yaw 15.8 deg off (mod 90), B pushed 9 mm.
  The remaining metric is B's 9 mm shift + the yaw.  (Original non-sym metric 0.474: A is ~90 deg from the literal yaw goal,
  which is the same physical stack by the cube's symmetry.)  Chain: KHCLF census carry hand-off (s1) -> restart 1 (FU2,
  0.097) -> restart 2 (FU2B, 0.011).  Restart 3 (FU2C) queued.  Caveat: one seed; s1 is the only reproducible carry hand-off.
- ABRFS unseen s10-15: 2/6 (s11, s14); ABRRSL s10-13: 2/4 (s11, s13).  The s0-9 advantage (8/10 vs 2/10) is NOT replicating
  so far on unseen seeds.
- 07:00 memguard fired: 06:07 avail 4 GB -> cpu slots 1; 06:15 avail 2 GB -> killed PIPE s3 (not re-queued; pipes from
  non-carry hand-offs were 0/3).  Back to cpu slots 2 (3 jobs total) -- 4 concurrent full runs do not fit here.
  ABRFS unseen s10-15: 2/6; ABRRSL s10-14: 2/5.
- 07:21 ABRFSEC s1 (thumb floor): miss 0.623, but now PINCHES (63 steps from k 11; ABRFS s1 never pinched) without lifting.  ABRFS unseen s10-17 4/8 (s11, 14, 16, 17); ABRRSL s10-17 3/8 (s11, 13, 16).
- 07:29 FU2C (restart 3): identical to FU2B (0.0109 at T, held 0.0278) -> a fixed point / local minimum (B shoved 9 mm + 16 deg yaw).  ABRFS s18 miss.
- 07:29 Re-plan for the last ~2.5 h: hold-window arm moved to the GPU (ABRFS15 = ABRFS + HOLD_K=15, s0-9; CPU Allegro ~25 min / seed is too slow) after the local baseline; CPU: pipe.sh with ONLY_CARRY=1 on s6-9 (census, and the SymH held + FEFF restart only if the hand-off is a CARRY).
- 07:45 UNSEEN seeds 10-19, paired, same machine: ABRFS 5/10 (s11, 14, 16, 17, 19) vs ABRRSL (local ABRRS) 4/10 (s11, 13,
  16, 18); discordant 3 / 2, McNemar p = 1.  persist_generic: ABRFS s14, 16, 17, 19 persist; s11 held but NOT persistent
  (persist 0.189).  => the s0-9 gap (8/10 vs PACE-ABRRS 2/10) does NOT replicate on unseen seeds against a same-machine
  baseline.  Local ABRRS is much stronger here (4/10 unseen) than PACE ABRRS was on s0-9 (2/10): part of the s0-9 gap may be
  machine / seed variation.  The local ABRRS repeat on s0-9 (ABRRSL s2-9 running; s0-1 0/2) decides the s0-9 comparison.
- 07:54 ABRFSEC (ABRFS + exploration thumb floor) on the no-pinch seeds 1, 12, 13: 0/3 (s1 now pinches, no lift; s12, s13 unchanged) -> the floor is not the fix for the remaining discovery misses.  ABRRSL s2: miss (ABRFS solved s2).
- 08:12 Local KHCLF census s0-3, 5-9 (s4 not run): CARRY 1 (s1), PUSH 5, NONE 3 (PACE: CARRY 2 / PUSH 3 / NONE 4 / FLICK 1;
  s5 CARRY on PACE is PUSH here).  So the stack chain (carry hand-off -> held SymH + FEFF restarts) has exactly one seed to work
  from on this machine; pipes with ONLY_CARRY=1 on s6-9 stopped at the class check (NONE / PUSH / NONE / PUSH).
  ABRRSL s0-5: 1/6 (s4; s0 transient, s5 near 0.0093 at T) vs ABRFS s0-5 4/6.  CPU now runs a paired ABRFS / ABRRS comparison on
  unseen s20-23 (labels ABRFSC / ABRRSLC, JAX_PLATFORMS=cpu).
- 08:31 ALLEGRO, PAIRED SAME-MACHINE COMPARISON COMPLETE (GPU, seeds 0-19):
    ABRFS 13/20 [Wilson 0.43, 0.82]  vs  ABRRSL (local ABRRS) 7/20 [0.18, 0.57];  discordant 9 / 3, exact McNemar p = 0.15.
    s0-9: 8 vs 3 (6 / 1);  s10-19 (fresh): 5 vs 4 (3 / 2).  PACE ABRRS on s0-9: 2/10.
  Reading: ABRFS is ~2x the baseline in point estimate and never much worse, but n = 20 does not establish it (p 0.15), and the
  fresh-seed half is a near tie.  ABRRSL's held solves are less persistent (s6 persist 1.61, s13 0.013) than ABRFS's (12/13
  persist < 0.01; s11 does not).  Needs ~40 more paired seeds to settle.
- 08:37 ABRFSC s20 (CPU) SOLVED; ABRFSC s21 OOM-killed at the 16 GB cap (CPU Allegro needs > 16 GB) -> cpu memmax 20G, s21 re-queued.
- 09:21 PROPOSAL 3 (hold window 15 instead of 5, on top of ABRFS): ABRFS15 (GPU) s0-4 3/5 (s0, 2, 4) vs ABRFS 3/5 (s0, 2, 3)
  on the same seeds -- gains s4, loses s3; ABRFS15C (CPU) s0-1 1/2.  No measurable effect at this n.  CPU paired fresh seeds:
  s20 both solve, s21 ABRRSLC solves (ABRFSC s21 re-queued after the OOM kill), s22 ABRFSC miss.

## Round 2 (user back 09:48; asked: paired ABRFS vs ABRRS seeds in < 1 h with 2 GPU jobs, stop early if not heading to
## significance; meanwhile mechanisms of the no-thumb Allegro seeds and of the stack failures -> new general changes)
- 09:48 Killed ABRFS15 8:10 (proposal 3 inconclusive: 4/8 vs ABRFS 6/8).  GPU queue: ABRFS / ABRRSL 24:32 then 32:40, one
  process per arm per round (compile once per 8 seeds).  GPU slots 1 now, -> 2 automatically when a CPU Allegro job ends and
  >= 15 GB is free (CUDA crash watch: the other session saw illegal-memory-access with 2 GPU jobs).  CPU slots 0.
  Stop rule: after round 1 (s24-31) if the discordant split on all fresh seeds (10-31) is ~even, stop.
- 09:51 MECHANISM, Allegro ABRFS misses (s0-23): three kinds.  (a) s1, s15: true incumbent never leaves do-nothing (0.638;
  every fidelity cycle starts and ends at 0.638; LPEC: B-stationary, 0 biactive), no finger reaches the bar in the returned plan.
  (b) s12, s13, s18: near-side fingers on the bar, thumb 20-54 mm away; thumb_reach: s13 / s18 thumb OUT OF REACH from the
  wrist pose (best reachable gap 17-46 mm: early near-side contact pins the wrist short of a pinch pose, the 11-27 ABa trap);
  s12 reachable (-3.6 mm) but never closes.  (c) s4, s10, s22, s23: pinch without lift.  Seed geometry: bar close to the wrist
  in y (<= 34 mm) solves 1/5 vs 13/18 otherwise.  Common thread with the stack: the outer loop accepts only TRUE-metric
  progress, so partial contact progress earns nothing (do-nothing / push incumbents win), and fidelity cycles restart from
  that incumbent (s1 / s15 re-explore from the do-nothing plan every cycle).
  NEW (opt-in, shared driver, backup results/lfddp_v_dump_rs_pre_cycfrom.py.bak): CYC_FROM=work|stale -- start fidelity-
  cycle excursions from the LFDDP working plan instead of the true incumbent (stale: only while the incumbent is still the
  do-nothing value).  Test: ABRFSWC (ABRFS + CYC_FROM=stale, CPU) on the miss seeds 1, 12, 13, 15, 18.
  Stack test: CS_KH80S = early switch (stage 1 80 its, BLUR 1:80:30) on the held SymH task, s0-9: does it raise the carry
  hand-off rate (KHCLF: 1/9)?  Carries then go through the FU2-style restart.
- 09:55 MECHANISM, stack placement (carry plans, true rollouts): the one near-solve FU2B lifts A to 68 mm and first comes within
  50 mm (xy) of B with A's bottom 43 mm up (over B); the misses (FU1 / FU2 s1, PIPE s5) lift A <= 51 mm and arrive with A's
  bottom 3-19 mm up -> A runs into B's side and shoves B 19-25 mm, ending 39-44 mm off centre.  Clearance is the placement
  blocker (round-2 finding, now on full-stack plans).  Candidate cause, general: the contact-attraction barrier acts on ALL
  contact pairs, incl. A's corners vs B and the cubes vs the table -- it pulls A toward B's side and toward the table.
  NEW (opt-in, shared driver): BAR_ROBOT=1 -> LFDDP barrier only on contacts with an actuated (robot) body; BAR_ROBOT=2 ->
  only robot - free-body (movable object) pairs (also drops Allegro fingertip - table attraction).  Checked: stack keeps the
  4 pad - cubeA contacts of 16; Allegro keeps fingertip - bar (BAR_ROBOT=2 drops the 4 fingertip - table pairs).  The lifted
  IP's own barrier (bounds on all contact forces) is unchanged.  Tests (CPU, front of queue): FU2R = FU2 + BAR_ROBOT=1 from
  CARRY_1; PIPER = PIPE s5 + BAR_ROBOT=1; ABRFSRC = ABRFS + BAR_ROBOT=2 on the wrist-trap seeds 13, 18.
- 10:09 ABRFSC s21 OOM-killed at the 20 GB cap (CPU Allegro > 20 GB); Allegro mechanism tests moved to the GPU queue (ABRFSR = BAR_ROBOT=2 s13, 18; ABRFSW = CYC_FROM=stale s1, 12, 13, 15, 18), ahead of paired round 2.
- 10:16 PIPER s5 (PIPE + BAR_ROBOT=1): 2.52, PUSH-class (jaws on A 63 steps, lift 19 mm) -- much WORSE than PIPE s5 0.34.  ABRFS round-1 s24-30: 5/7.
- 10:19 FU2R s1 (FU2 + BAR_ROBOT=1, one restart from CARRY_1): 0.037 at T, held 0.060 (FU2: 0.097 / 0.128); A lifted to 69 mm
  (FU2 51 mm) and ends ON B (dz 49.9 mm, 19 mm off centre, B pushed 15.5 mm) -- consistent with the clearance hypothesis.
  PIPER s5: A never reaches B (150 mm away, max lift 19 mm), 2.52.  BAR_ROBOT on the stack: 1 better, 1 much worse (n = 2,
  inconclusive; only two carry starts exist on this machine).
- 10:19 Placement mechanism test with n > 2: grasped sym held stack (G2SHR line; PACE 3/10 held), seeds 0-5, paired: G2SHRFB (+FEFF +BAR_ROBOT=1) vs G2SHRL (local baseline), interleaved with the CS_KH80S census on the CPU queue.
- 10:20 ABRRSL s24 miss (held 0.0137; ABRFS solved).  ABRRSL lines are slow on misses (LPEC rounds, ~30 min / seed) -> ABRRSL 28:32 started as a separate GPU line; the 24:32 line is stopped automatically after s27.
- 10:24 CS_KH80S (early switch, held SymH) s0 PUSH, s1 NONE (loses the only carry seed) -> dropped.  Early switch does not raise the carry rate.
- 10:35 PAIRED TEST so far (seeds 0-20, 22-28; s20-23 are CPU-vs-CPU pairs, s21 excluded: ABRFSC OOM-killed):
  ABRFS 18/28 vs ABRRSL 9/28, discordant 12 / 3, exact McNemar p = 0.035.  Fresh seeds alone (10-28): 6 / 2.
  Heading to significance -> round 2 (s32-39) dropped; finishing s29-31 (ABRRSL 28:32 running).  2 GPU jobs ran ~50 min
  side by side with no CUDA errors.
- 10:45 *** PAIRED TEST FINAL (09:47-10:45; same machine; s20-23 CPU-vs-CPU, s21 excluded) ***
    all 31 seeds:   ABRFS 19/31 [0.44, 0.76]  vs  ABRRSL 10/31 [0.19, 0.50];  discordant 12 / 3;  exact McNemar p = 0.035
    fresh s10-31:   ABRFS 11/21 [0.32, 0.72]  vs  ABRRSL  7/21 [0.17, 0.55];  discordant  6 / 2;  p = 0.29
  ABRFS beats ABRRS at p < 0.05 over all paired seeds; the fresh-seed half alone is in the same direction but underpowered.
- 10:47 ABRFSR s13 (ABRFS + BAR_ROBOT=2, a wrist-trap miss; ABRFS 0.613 = no lift): 0.207, bar lifted 36.7 mm and HELD (persist 0.207) without a thumb pinch -- partial progress.
- 10:53 ABRFSR s18: 0.617 (no change).  Queued ABRFSR s0-9 (paired with ABRFS 8/10) to check BAR_ROBOT=2 for regressions.
- 10:55 ABRFSW s1 (CYC_FROM=stale): 0.614 (ABRFS 0.638); cycles 1-2 started from the working plan, then the incumbent moved (0.617) and later cycles used it; small progress, no lift.
- 11:12 CYC_FROM=stale (ABRFSW) on the ABRFS miss seeds 1, 12, 13, 15, 18: 0/5 rescued (0.61-0.64; tiny moves off do-nothing on s1, s15) -> NEGATIVE: restarting cycles from the working plan does not recover the no-approach / wrist-trap misses.  G2 grasped stack so far: FB s0 0.132 / s1 0.021 / s2 1.19 vs L s0 0.108 / s1 0.254.
- 11:38 BAR_ROBOT=2 on Allegro, ABRFSR s0-9: 6/10 vs ABRFS 8/10 (loses s6 [0.034] and s9, gains none); with s13 partial lift
  (37 mm) and s18 unchanged on the trap seeds -> NEGATIVE as a default.  The fingertip-table / passive-contact attraction is
  not what blocks the Allegro misses.
  Grasped stack (G2, held SymH) paired so far: FB (FEFF + BAR_ROBOT=1) s0-3 = 0.132 / 0.021 / 1.19 / 0.085 vs L (baseline)
  s0-2 = 0.108 / 0.254 / 0.111: no solves either side (PACE G2SHR 3/10).  At-T metrics are close to solved for FB s1 (0.0096)
  and s3 (0.012), i.e. transient arrivals.
- 11:39 GPU idle -> paired round 2 (s32-39, ABRFS / ABRRSL) queued as extra evidence.

## Round 3 (11:48, user request): capsule A with spherical feet on a FIXED B
- Existing cube stack contacts (bench_tasks.GripperCubeStack): A = box; 4 hidden 4 mm spheres at A's bottom corners collide
  with the table and with B's box (sphere-box); B's 4 bottom corner spheres with the table; pad spheres with A's box.  No
  box-box, no A top corners, no pad-B.  B is a free 100 g cube with its pose in the cost.
- NEW loc_tasks.GripperCapsuleStackFB (+H, Heavy100, HHeavy100): A = upright capsule (r 2.5 cm, 8 cm) on 4 hidden spherical
  feet (r 4 mm, ring 1.5 cm) as GripperCapsuleLift; B = STATIC box (no joint, out of state and cost); goal = A's feet on B's
  top centre, A's start yaw (capsule is round), at rest.  12 contacts (4 pad-capsule, 4 feet-table, 4 feet-B).  Checks: A at
  rest drifts 0.09 mm in 4.5 s; A placed at the goal settles 0.64 mm.  Limitation: only the feet collide with B, so the
  capsule body may overlap B's side by <= 1 cm (as the cube version's corner spheres).
- Runs (CPU, scripts/fb.sh, held goal + held selection): FBK = KHCLF recipe with a heavy capsule stage 1; FBA = plain A*;
  seeds 0-5.  The remaining grasped-cube-stack (G2) lines were dropped.
- 12:00 MACHINE REBOOTED (out of RAM ~11:50): memguard only matched 'GripperCube' and could not kill the capsule runs
  (GripperCapsule...); 3 capsule + 2 Allegro jobs exceeded RAM.  Lost: FBK / FBA s0-1 (in progress), ABRFS / ABRRSL s33-35.
  Fixes: memguard matches 'Gripper'; the JAX compile cache moved from /tmp (wiped by the reboot) to ~/.cache/mujodico_ippas
  (pace_env.sh).  Lost lines re-queued; 2 CPU + 2 GPU jobs.
- 12:08 Capsule runs OOM at 16 GB and again at 26 GB (cold-cache FBK s0 peaked 24 GB in 10 min; cube full runs were ~15 GB) -> cpu memmax 40G, 1 capsule job at a time.
- 12:16 memguard killed FBK s0 at 12:12 (1 GB free); capsule runs use ~26 GB each (cold cache) -> 1 capsule + 1 Allegro job at a time; ABRRSL 33:36 stopped and re-queued.
- 12:43 ROOT CAUSE of the capsule OOMs: the STATIC (jointless) B.  Peak RSS until the first iteration: static-B capsule
  stack > 30 GB (still compiling at 8 min), free-B capsule stack (mech_tasks.GripperCapsuleStack) 7 GB.  FIX: GripperCapsuleStackFB
  now subclasses GripperCapsuleStack (B keeps its free joint) and holds B with dof damping 1e5 N s/m (lin) / 1e3 (rot), mass
  unchanged; B out of the cost; A goal yaw = start yaw.  (A x1000 mass instead sank B 5.4 mm into the soft table under the true
  law.)  Checks (true law): rest drift 0.09 mm; A placed at the goal stays (0.09 mm); C MuJoCo: a 20 N shove moves B 0.36 mm in
  2 s.  FBH compiles in 7 GB (first TRACE 367 s).  Static version kept as GripperCapsuleStackStatic (unused).  Queue relaunched
  (FBK / FBA s0-5; cpu 2 slots, 16G cap).
- 13:09 FBA s0 (capsule on fixed B, plain A*): 1.30 at T, PUSH (capsule pushed 130 mm, tilted 13 deg, ends 102 mm from B, max lift 20 mm); B moved 0.1 mm (fixing works).  ABRFS s36 miss (0.479); ABRRSL s33 OK, s34 OK, s35 miss.
- 13:21 FBK s0 OOM-killed at the 16 GB cap in LPEC round 6/6 with best 0.994 (miss; counted, not re-run).  cpu memmax -> 22G (running scopes raised).  ABRFS s39 OK (0.0061).  Allegro paired so far: 35 seeds, ABRFS 22 vs ABRRSL 12, discordant 13/3, p 0.021.
