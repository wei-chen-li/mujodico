# Handoff: workstation session 2026-11-29 (cube stack, capsule stack, Allegro bar lift)

Picks up from `handoff_2026-11-28_r3/NOTES.md`. Everything this session ran is logged with timestamps in `NOTES.md` (same
folder). This file is the short version: what changed, what the results are, how to rerun on a cluster, what is unfinished.

## 1. Results in one table

| task | best configuration | result | baseline (same machine, same seeds) |
|---|---|---|---|
| Allegro bar lift, held (`AllegroBarLiftH`) | **ABRFS** = ABRRS + `FEFF=1` | **22/37 held** (all solves persist) | ABRRS 12/37; discordant 13 / 3, exact McNemar **p = 0.021** (fresh seeds 10-39 alone: 14/27 vs 9/27, p = 0.18) |
| Cube lift | unchanged (FHS held 6/20, FPJMR 16/20 at T only) | not worked on this session | |
| Cube stack, full task | none | 0 solved from scratch. Best plan: **0.0109** (A physically on B, 9 mm off, 16 deg; seed 1 only) via a restart chain | KHCLF best 0.283 (a drag) |
| Capsule on fixed B (`GripperCapsuleStackFBH`, new) | in progress | FBA s0 1.30 (push), FBK s0 0.994; s1-5 unfinished | |

Gallery of rollouts (private artifact): https://claude.ai/artifact/3MHrZEyKj7bcHf6D63FWHY

## 2. Code changes (all opt-in; defaults unchanged)

Shared driver / patches (backups of the pre-session versions in `results/*.bak`):
- `handoff_2026-11-25_mech/scripts/plfv_dump.py`: imports `handoff_2026-11-29_local/scripts/loc_tasks.py` (task variants) and
  applies `feff_patch` when `FEFF=1`.
- `handoff_2026-11-25_mech/scripts/lfddp_v_dump_rs.py`:
  - `CYC_FROM=work|stale`: fidelity-cycle excursions start from the LFDDP working plan instead of the true incumbent
    (`stale`: only while the incumbent is still the do-nothing value). Tested: 0/5 misses rescued. Not recommended.
  - `BAR_ROBOT=1|2`: LFDDP contact barrier only on contacts with an actuated body (`2`: only robot vs free-body pairs). Tested:
    Allegro 6/10 vs 8/10 (worse); stack mixed (n = 2). Not recommended as a default.
- `pace_env.sh`: on PACE (`/storage/ice1` exists) as before; elsewhere the JAX cache goes to `~/.cache/mujodico_ippas` and
  Gurobi to `~/gurobi.lic`. **The V15 flags run `--lpec` (Gurobi), contrary to the 11-29 TRANSFER.md.**

New in `handoff_2026-11-29_local/scripts/`:
- `feff_patch.py` (`FEFF=1`, `FEFF_K`, `FEFF_POST` default 0.1, `FEFF_ACT` default all): servo-force effort. The control cost
  R is applied to the servo error `u + q0 - q - (kv/kp) qdot` instead of the target's offset from home (posture term kept at
  x0.1). Pressing costs, holding a pose in free space is nearly free. Unit check: `test_feff.py`.
- `loc_tasks.py`: task variants.
  - `<Base>Aniso<b>`: planning objects damped on x, y, rotations, z free (proposal 1, negative).
  - **`GripperCapsuleStackFB`** (+`H`, `Heavy100`, `HHeavy100`): upright capsule A (r 2.5 cm, 8 cm) on 4 hidden spherical feet
    (as `GripperCapsuleLift`), stacked on cube B held fixed by dof damping 1e5 N s/m (lin) / 1e3 (rot), mass unchanged; B out of
    the cost; A's goal yaw = its start yaw. 16 contacts. **Do not make B a jointless static body**: that variant
    (`GripperCapsuleStackStatic`, kept for reference) takes > 30 GB to compile vs 7 GB.
- Run wrappers (each takes `<seed or a:b> <label> [VAR=val ...]`): `allegro_abrrs.sh` (ABRRS line; `FEFF=1` makes it ABRFS),
  `census_khclf.sh` / `full_khclf.sh` (KHCLF stack line), `fb.sh` (capsule-on-fixed-B, mode `K` or `A`), `g2.sh` (grasped
  stack), `pipe.sh` (stack chain, section 4).
- Analysis: `stats.py` (Wilson CI + exact McNemar on shared seeds), `pinch_stats.py`, `probe_allegro.py`, `probe_cube.py`,
  `classify_loc.py` (classify.py with all variants), `render_gifs.py` (true-law rollout GIFs).
- Local infrastructure (workstation only, not needed on Slurm): `qworker.sh` (pull queue with a process-count cap and a
  per-job `systemd-run` memory cap), `memguard.sh`, `memprobe.sh`, `relocate.sh` (copy of the transfer pack's).

## 3. What we learned (mechanisms)

- **Allegro.** Posture effort (`R (u - u_ref)^2`) taxes a closed thumb on every step, so the far-field attraction moves the cheap
  wrist instead. Servo-force effort doubles thumb acquisition (pinches 6/9 vs 4/10). FEFF *alone* (ABRF) solves 1/10, because
  FEFF barely charges a wrist press (kp 400), which brings back the servo dead zone. FEFF **plus** the slack deadband (ABRFS)
  converts almost every pinch into a held 70-80 mm lift. Remaining misses: (a) no approach: the true incumbent stays do-nothing,
  and every fidelity cycle restarts from it; (b) wrist trap: near-side fingers touch first and pin the wrist where the thumb is
  out of reach (s13, s18: best thumb gap 17-46 mm); (c) pinch without lift. The exploration-only thumb effort floor,
  `CYC_FROM` and `BAR_ROBOT=2` did not fix them.
- **Cube stack.** (1) Carry hand-offs are rare: KHCLF census CARRY 1/9 here (only s1 is reproducible across machines).
  (2) LFDDP's local descent turns a carry hand-off into a drag (KHCLF s1: 2.65 -> 0.307 within 60 iterations). (3) Restarting
  from that carry on the **held, yaw-mod-90 goal** (`GripperCubeStackSymH`) keeps the carry (0.098); a second restart gives
  0.0109, a third is a fixed point. (4) Placement: misses carry A at <= 51 mm and hit B's side; the near-solve lifts A to 68 mm.
- Negative this session: aniso planning object (proposal 1); squeeze x lift curvature probe (proposal 4: no clean saddle);
  early stage switch (loses the carry seed); force effort on the gripper (census NONE 4/4); hold window 15 (no gain).
- The literal yaw goal of the cube stack penalises a physically identical stack (A at +90 deg): use the Sym (yaw mod 90) goal.

## 4. How to run on the cluster

Setup (once):
```bash
./mujodico/docs/handoff_2026-11-29_local/scripts/relocate.sh $PWD   # only if the repo is not at the PACE path
python3.12 -m venv .venv && .venv/bin/pip install -r ../env/requirements_pace_2026-11-29.txt   # env/ from the transfer pack
echo "$PWD" > .venv/lib/python3.12/site-packages/_mujodico_dev.pth
```
`L=mujodico/docs/handoff_2026-11-29_local/scripts`. Results go to `handoff_2026-11-29_local/results/{cpu,gpu}` (rows `c.jsonl`,
`g.jsonl`, logs, plans). Every wrapper calls `handoff_2026-11-25_mech/scripts/run_dump.sh`, so the Slurm pull workers of
round 3 (`handoff_2026-11-28_r3/scripts/*worker*.sbatch`, `pull_worker.sh`) can run these lines unchanged.

Allegro (GPU; ~5 min per seed, 2 GPU jobs per 16 GB card ran fine at `MEMFRAC=0.4`):
```bash
bash $L/allegro_abrrs.sh 40:50 ABRFS FEFF=1          # new recipe
bash $L/allegro_abrrs.sh 40:50 ABRRSL                # paired baseline (ABRRS)
.venv/bin/python $L/stats.py mujodico/docs/handoff_2026-11-29_local/results/gpu/g.jsonl --labels ABRFS,ABRRSL --pair ABRFS:ABRRSL
JAX_PLATFORMS=cpu .venv/bin/python mujodico/docs/handoff_2026-11-28_fixes/scripts/persist_generic.py \
  mujodico/docs/handoff_2026-11-29_local/results/gpu/plans ABRFS AllegroBarLiftH 40:50     # held / persistence check
```
Capsule on fixed B (CPU, `JAX_PLATFORMS=cpu`; ~7 GB to compile, up to ~20 GB in LPEC rounds; give each job >= 24 GB):
```bash
bash $L/fb.sh 0:1 FBK K      # KHCLF recipe, heavy capsule in stage 1
bash $L/fb.sh 0:1 FBA A      # plain A*
```
Cube stack chain (CPU): census hand-off -> restart on the held SymH goal + FEFF (only if the hand-off is a CARRY):
```bash
ONLY_CARRY=1 bash $L/pipe.sh <seed>        # labels CS_KHCLF (census), PIPE (restart)
# a second restart from the result, as FU2B:
XFLAGS="--from-us <plans>/PIPE_GripperCubeStackSymH_{seed}.npz" TASK=GripperCubeStackSymH bash $L/full_khclf.sh <seed> PIPE2 \
  HELD_SEL=5 HELD_ROBOT=1 HOLD_ROBOT=1 PLAN_MODEL=GripperCubeStackSymHHeavy100 FEFF=1
```
Rollout GIFs: `MUJOCO_GL=egl .venv/bin/python $L/render_gifs.py <out dir> <spec.json>` (spec format in the script header).

## 5. Resource notes (from this workstation; matter on any machine)
- Memory per job: cube / capsule full runs 7 GB compiling, 11-20 GB in LPEC rounds; Allegro 6-11 GB (CPU Allegro > 20 GB).
  Too many jobs at once crashed the 62 GB workstation once; cap per-job memory.
- Compile is ~4.5 min per process (tracing; the persistent XLA cache does not remove it), so put 8-10 seeds per line.
- Two GPU jobs on one card ran > 1 h without CUDA errors (another session had reported illegal-memory-access with two).
- `pkill -f <script name>` from an agent shell also kills that shell; match with a bracket pattern (`qworke[r]`).

## 6. Unfinished when the session ended
- Allegro: ABRRSL s38-39 (ABRFS s38 near miss, s39 solved), ABRFSC s21.
- Capsule on fixed B: FBK / FBA s1-5 (s0 done: both miss). Rerun from s1.
- Census `.pkl` dumps (`results/cpu/*.pkl`) are not committed (8 MB each); rerun a census line to regenerate one.

## 7. Suggested next steps
1. Make ABRFS the Allegro default; confirm on ~40 more fresh paired seeds (the fresh-seed half alone is p = 0.18).
2. Capsule on fixed B: finish s1-9 of FBK / FBA; if it still pushes, run the stack chain (pipe.sh-style restart on the held
   goal) on its carry hand-offs.
3. Stack: the restart chain works from a carry but carries are rare; raising the first exploration's carry rate is the
   bottleneck. The common thread on both tasks is that the outer loop accepts only true-metric progress, so contact without
   motion earns nothing; a non-monotone working point is the principled fix but is close to keeping several contact-mode
   candidates (not built; needs your OK).
