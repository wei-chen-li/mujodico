# PACE session notes (2026-11-24)

Goal (user): solve the SimToolReal (Allegro tool use) and OmniReset (gripper assembly) benchmark tasks of
handoff_2026-11-23_bench with our method (PLF-V V15), or find out what must change, computationally efficiently.

## Environment (PACE ICE)
- Repo: /storage/ice1/5/3/gchou3/mujodico-dev/mujodico_transfer_2026-11-24/mujodico-main-dev (relocate.sh run).
- `.venv` (python 3.12.5 module), requirements_freeze minus cyipopt (needs system IPOPT; IPOPT baselines only).
- `source pace_env.sh`: caches on /storage (HOME QUOTA IS FULL, 30/30 GB -> solver crashed writing
  ~/.cache/mujodico_ippas), Gurobi = PACE token-server license (works with pip gurobipy 13.0.3), MUJOCO_GL=egl.
- GPUs: `salloc --no-shell -A gtisc -p coe-gpu --gres=gpu:h200:1 -c 16 --mem=64G -t 3:30:00`, then
  `scripts/node_queue.sh <jobid> <jobfile> <parallel>` (lines: `[ENV=..] Task a:b label out.jsonl [flags]`).
- SCRATCH FILE QUOTA: /storage/ice1/5/3/gchou3 hit 1,000,000 / 1,000,000 files (268/300 GB) at 10:35 -> Ppre
  CubeLift/CubeStack crashed writing the export cache. Fix: IPPAS_JAX_CACHE now node-local /tmp/$USER/mujodico_ippas
  (28 TB local RAID on the H200 nodes; seeded from /storage/.../cache); uninstalled unused sympy+mpmath from .venv
  (~3.5k files) so logs/plans can still be created. Venv = 35k files; the rest of the 1M is other projects.
- Checks passed: check_table.py (CPU) witnesses 0.0000 / 0.0002; GPU smoke GripperCubeLiftGrasped 2/2.

## Experiments
### E1: how much is grasp discovery? (witness-prefix inits, label Ppre / Phalf, results pace_pre.jsonl)
`scripts/make_inits.py`: witness controls up to the step where the grip starts closing (k = 20-27), then held
("pre"), or up to k/2 ("half"). PLF-V V15 with `--from-us`. All 15 witnesses certify (<= 0.0013).

### E2: contact-graph reach term (label R10 / R3, results pace_reach.jsonl)
`scripts/reach_patch.py` (env REACH_W, hook in bench plfv.py): stage cost + w * sum_g min_b |p_g - c_b|^2 over
robot geoms g (bodies under an ACTUATED joint) with a contact pair to a handle b (scored free body, or a free body
that has a contact pair with a scored body = the tool). Auto-detected: gripper pads -> cube/peg/drawer/leg;
Allegro fingertips (+palm for hammer) -> tool. Fixed weight (no anneal yet).

## Results (rows on the GPU nodes' /tmp/gchou3/pace_results/<queue>/; true-law metric, success < 0.01)
- Ppre GripperCubeLift: 2/2 (0.0013, 0.0025; 132 s incl. compile, then 5 s). Given the pre-grasp, the lift is easy.
- Ppre GripperCubeStack s0: miss 0.575 (3671 its, 900 s). PLF-V's first exploration LEAVES the given approach (wrist 15 cm
  away by k20), then drags A along the table into B's side (A 3.7 cm off, 5 cm low, yaw 49 vs 90 deg); never lifts.
  The pre-grasp init does not help stacking: the grasp is dropped before it pays off.
- R10 (sum mode) GripperCubeLift s0: miss 0.560 (1833 its, 705 s). The reach works (pads 11-17 cm -> 3-6 cm by k5) but
  the per-pad sum rewards CLOSING the jaws (pads nearer the centre) -> jaws 3.7 cm apart < 5 cm cube -> side-hug local
  minimum (one pad on the -x face, other off the -y side). Sum mode abandoned (other sum runs stopped).
- Fix: REACH_MODE=centroid: pull the pads' CENTROID (pinch point; fingertip centroid on Allegro) to the handle COM.
  Reaches it only when enclosing; jaw opening does not move it; along the CubeLift witness it falls 0.0186 -> 0 at the
  grasp and stays 0 while carrying (no bias on grasp-and-carry plans). Runs C10/C30.
- C30 (centroid, w 30) CubeLift s0: SOLVED 0.0030 (2465 its, 777 s incl compile) -- first full lift from the real start at
  H50 (was 0/15). Real pinch (pads on opposite faces from k15) but the cube RATTLES k20-45 (up to 0.63 m/s, z 3-6 cm) in a
  loose pinch (jaws 6.1 cm apart, 5 cm cube) before settling at the goal at rest. Likely causes (untested): stage cost
  only on object pose (no motion penalty; velocity weight is terminal-only), grip force free until slip, PLF-V stops at
  the first true-law success (stop 0.003) with no polish.
- C10 CubeLift s0: near miss 0.0183. C10 s1: miss 0.541 -- another local minimum of the centroid potential: with
  INDEPENDENT jaws, closing one jaw (jr -> 0.002 by k5) shifts the centroid laterally; the gripper descends straight
  down BESIDE the cube (both pads on its -x face) and the cube blocks the lateral move (potential-field local min).
- B0 (no reach, same day) CubeLift s0: miss 0.567 (cube untouched).
- Ppre (witness approach given) misses everywhere except CubeLift: CubeStack 0.575/0.487, PegInsert 1.059/1.059,
  Drawer s0 0.420, LegTwist s0 3.066 -- the SAME values as from scratch. For stack/peg/drawer/leg the obstacle is the
  post-grasp manipulation (lift-over, roll+insert, flip+push, insert+twist), not reaching.
- Next: witness-prefix ladder F50/F60/F70(/F80 drawer) on seed 0 (init metrics: stack 4.27/1.04/0.16, peg 1.24/0.46/0.089,
  drawer 0.75/0.67/0.27 (f70/f80), leg 2.96/2.70/0.29) -> which phase PLF-V cannot complete.
- CubeLift tally (real start, H50): B0 (no reach) 0/3 (0.567/0.554/0.553); C10 0/3 (0.018/0.541/0.560);
  C30 2/3 (0.0030/0.440/0.0025).
- Witness-prefix ladder, seed 0 (prefix of the witness then hold; PLF-V V15 --from-us):
  CubeStack: pre(k27) miss, F50(k45) OK 0.0062, F60 OK 0.0025, F70 miss 0.026 (non-monotone)
  PegInsert: pre(k20) miss 1.06, F60(k54) OK 0.0072, F70 OK 0.0028
  Drawer:    pre(k24) miss 0.42, F80(k96) OK 0.0001 (F50/F70 pending)
  LegTwist:  pre(k20) miss 3.07, F70(k84) OK 0.0034 (F50/F60 pending)
  -> the hard window is grasp-close + lift (+ peg roll) right after the pre-grasp; the endings are solvable.
- CPU-only works (JAX_PLATFORMS=cpu, no code change): Ppre CubeLift 2/2 on a 16-core CPU node, 272 s cold / 15.6 s warm
  vs H200 132 s / 5 s; ~2.4 cores per solve -> a 24-core CPU node runs ~7 solves, about a GPU allocation's throughput
  (the H200 runs are CPU-bound, GPU util 13-79%). Allegro: keep on GPU.
- 2026-11-24 ~12:20: 6 ice-cpu nodes (24 cores, 6 h, jobs 7287949..7287994), 40 single-seed solves (labels <L>_s<seed>):
  C30 CubeLift s3-9, C100 CubeLift s0-4, C30 {Stack,Peg,Drawer,Leg} s0-2, C30pre (reach + pre init) s0-1, B0 s0-1.
- AllegroHammer s0, centroid reach w30 (AC30, H200, FULLLAW): "miss 0.0896" (do-nothing 0.16), 970 s incl. compile
  (~16 min, vs 1-2 h/seed on the old machine). INVALID: the hand never grasps (tips 4-5 cm from the hammer COM), it slides
  the hammer ~8 cm on the table; the hammer rests at contact distance 0.0 (k115-116), lifts 0.7 mm (k117, 0.036 m/s, no
  contacts), then the TRUE LAW blows up: k118 11.6 m/s, 572 rad/s; k119 108 m/s; nail driven to -0.035 by the explosion.
  The solver exploited a judge instability. Suspects: the unsmoothed law's singularity at zero distance (BUILD_GUIDE:
  start objects 1e-4 inside their support) or the process-local plane-box collider of table_contacts.py (MuJoCo C shows
  no contact at k117). TODO: physical-validity guard on every result (max object speed / angular speed in the true
  rollout); diagnose and fix the blow-up before trusting any Allegro number.

## Prefix ladder complete (seed 0)
Stack pre 0.575 | F50 OK 0.0062 | F60 OK 0.0025 | F70 0.026;  Peg pre 1.06 | F50 0.159 | F60 OK 0.0072 | F70 OK 0.0028;
Drawer pre 0.42 | F50 0.029 | F70 OK 0.0007 | F80 OK 0.0001;  Leg pre 3.07 | F50 0.070 | F60 0.022 | F70 OK 0.0034.
Peg witness: approach k0-19, close k19-24, lift k26-33, carry + roll upright k33-49, lower k49-53, insert k56-68.
All 29 gripper plans PHYSICAL (max object speed <= 1.56 m/s, <= 10 rad/s); only AC30 hammer blew up.
AllegroHammer baseline A0 (no reach): 0.0102 = hand knocks the hammer into the air, it falls on the nail (known toss
loophole, handoff §2); no grasp.

## CubeLift reach sweep (real start): none 0/3, w10 0/3, w30 4/10, w100 3/5 (s3 near 0.048). Reach+pre on stack 0/2.

## Per-face candidate contact forces (scripts/pfilqr.py, minimal iLQR, CPU)
Candidates: robot geom x object box face (6), pyramid (4 edges) push-only, applied equal/opposite via qfrc_applied in a
smoothed MJX step; price w (gap + delta) |lam|^2; optional plain price rho |lam|^2; faces 'all' | 'side' (test only) |
'blocked' (generic: face blocked while an env contact with normal along the face normal lies on it and its clearance
< pad diameter -> gap + kappa (0.1 m)).  Unit test: ghost pinch on two side faces lifts the cube 2.5 cm in 5 steps.
- PF1 (all faces) s0: 0.638. Plan used the BOTTOM face (push-up from underneath; blocked by the table) -> blocked rule.
- PF2 (side faces) s0: price pulls pads onto OPPOSITE faces (w 1000: pad0 on y+ at 0.6 cm, padr0 on y- at 0) = pinch
  configuration with no reach prior; but lam := 0 collapses to do-nothing (ghosts did the squeeze/lift).
- PF3 (+ rho phase-out 10..1e4) s0: same pinch; phase-out stalls (rho 10: 55 its, rho 100: 1 it), rho 1000 drops lam to
  0 at once, true 2.58. Minimal iLQR also only reaches plan 0.36 on the relaxed problem (knife-edge stalls).
- Next: per-face discovery (ws 1..1000, blocked faces) then hand the w=1000 controls to PLF-V (--from-us), seeds 0-2.

## Cost breakdown (CPU sweep, 7 procs per 24-core node)
LPEC rounds largest on misses (Gurobi MILP 150-930 s/run: no Threads cap, 300 s TimeLimit hit; 3-6 rounds);
lifted IP 200-2000 its x 0.5 (alone) - 1.6 s (contended); compile ~4-5 min/process; LFDDP lin/fwd ~10-15% each;
true read-outs ~7-10%.  lpec 'fast' = Gurobi MILP branch choice + structured parallel-scan QP (GPU-oriented); the
Gurobi-free 'sign'/'local' branch rules were rejected on 11-23 (lost solves).

## Per-face, after closing the shortcuts
- v2 (blockage at the start state, priced +10 cm): relaxed plan 0.02-0.05 but via (a) the blocked bottom face anyway
  (quadratic price, small forces over many steps), (b) SINGLE-PAD CORNER CHEAT: pad at a vertical edge loads two
  perpendicular faces; with mu 1.2 > 1 friction on each cancels the other's normal -> pure lift from one pad.
- v3 (--faces drop0: start-blocked faces removed; --excl 100: one face per pad via residual sqrt(w (N_a N_b + eps))):
  relaxed plan only 0.46-0.51 (do-nothing 0.64); all pads gather on ONE face (one-sided push), no pinch; iLQR stalls.
  The PF2 opposite-face pinch depended on the corner shortcut.  Hand-offs to PLF-V: PF1h1000_s2 0.638, PFh100_s0 0.638,
  PFh100_s2 0.637 (cube untouched).  Per-face model: NEGATIVE once physically consistent.

## Correlated (configuration-space) smoothing of the contact law -- gradient probe (scripts/smooth_probe.py)
Model: K copies with the robot displaced by a shared delta ~ N(0, rho^2 diag) (servo targets shifted too); objects' next
state = mean over copies; cost untouched; single-shooting gradient at hold (far), half approach (mid), pre-grasp (near).
K=64, CubeLift: rho=0 flat (|g|/J 2e-4..1e-3) and AWAY from the cube everywhere.  rho 5-10 cm: |g|/J up 3-6 orders;
at rho 10 cm seed 0 toward the cube at far/mid/near with monotone line searches, and at NEAR the descent is
"descend + close both jaws" (the grasp cross term).  BUT high variance: direction/magnitude flip between rho values and
seeds (s1/s2 rho 10 cm flat/away); small rho (2-5 cm) near the cube is repulsive (few shoving samples); ~half the line
searches go uphill.  Verdict pending the K=256/1024 stability check.
GPU probe (H200 job 7290140, K=1024 seeds 0-2, K=4096 seed 0; results/probe/gpu_K*.txt):
- |g|/J 0.1-1.4 everywhere (current law ~2e-4), same magnitude at K=1024 and 4096; small line-search steps descend.
- FAR start: rho 10 cm toward the cube 3/3 seeds (cos +0.98/+0.55/+0.78; K4096 s0 +0.77); rho 5 cm AWAY 3/3 (shoving copies
  only); rho 15 cm mixed.  Attraction appears once the smoothing scale ~ distance to the object.
- MID mixed; NEAR (pre-grasp) inconsistent -- the K=64 "descend + close" was noise.  z and grip components mixed.
- Next (running): L-BFGS-B single shooting on the averaged model, K=512, rho ladder 10 -> 5 -> 2 -> 0 cm, seeds 0-2
  (scripts/smooth_opt.py, results/smooth_opt/), judged by the true law; per-level controls saved for PLF-V hand-off.

## Smoothing optimization (L-BFGS on the averaged model, K 512, rho 10 -> 5 -> 2 -> 0 cm): NEGATIVE
mix 1: smoothed J falls <= 3% at every level; intermediate levels throw/shove the cube (true 1-67, up to 40 cm away);
rho 0 returns to ~do-nothing (0.65-0.75) on seeds 0-2.  mix 0.5 (actual robot's contact result weighted 1/2): nothing
or 5-15 cm shoves.  Reading: grasp = rare joint event in the displacement cloud, shoving common -> the expectation's
descent follows the shove.

## Landscape tests A/C (2026-11-24 ~14:40; bench_tasks: COUPLED, TERMINAL_ONLY class attributes; variants
GripperCubeLift{Coupled,Term,CoupledTerm}, GripperCubeStack{...}; witnesses re-certified 0.0002 / 0.0000)
A = Robotiq-like coupled jaws (equality jr = jl, one grip actuator, FULLLAW=1); C = terminal-only object cost.
Runs: H200 job 7290527: CubeLiftCoupledTerm s0-4 (CT_s*); CPU: CubeLiftCoupled s0-4 (CP), CubeLiftTerm s0-4 (TM),
CubeLift B0 s3-4, CubeStackCoupledTerm s0-2 (CT); rows land.jsonl in /tmp/gchou3/pace_results/<queue>/ on each node.
Reach/peg leftovers: C30pre peg s0/s1 1.059/1.059 (all peg variants ~1.06).
A/C RESULTS (CubeLift, real start, 5 seeds, true metric): B0 0/5 (0.52-0.57); Coupled 0/5 (0.50-0.56); Term 0/5
(0.50-0.57); CoupledTerm 0/5 (0.47-0.60); vs centroid reach w30 4/10, w100 3/5.  NEGATIVE: the grasp is still not
discoverable from far without a prior on where the gripper goes; asymmetric jaws / stage-cost flicks are real but not
the blocker.

## Data-loss note (2026-11-24 15:45)
Node-local outputs (/tmp/gchou3/pace_results on the nodes) of released allocations were NOT copied back before scancel:
CPU 7287949, 7287994, 7287966, 7287972, 7287983 and H200 7290140, 7290527 (+ the first two H200s, which expired). All
result numbers are in this file; full rows/plans survive only for: the first two H200 nodes and 16 CPU rows (copied to the
session scratchpad ~12:40-13:00, archived in results/node_archives/scratchpad_plans_rows.tgz), node 7287957
(results/node_archives/cpu_7287957_pace_results.tgz), and everything written directly to /storage (inits, pf*/, probe/,
smooth_opt*/).  Fixed: node_queue.sh now tars each finished queue to results/node_archives/.
CubeStackCoupledTerm s0-2: 0.460 / 0.368 / 0.518 (0/3).  Leftovers: LegTwist C30 s1 2.99, B0 s1 3.05.
