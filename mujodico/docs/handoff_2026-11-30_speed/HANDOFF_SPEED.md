# HANDOFF_SPEED: how to run experiments fast (2026-11-30)

For: every active session that runs cube / stack / block / capsule / Allegro experiments.
Folder: `mujodico/docs/handoff_2026-11-30_speed/` (scripts/, results/).
Why: the user's iteration time (about 1 h for a seed or two) blocks prototyping. Target: a debug answer in minutes. Long-term goal: under 1 min per solve, never over 10 min.

## 0. Rules for your next experiments

1. **Run gripper tasks (cube, stack, block, capsule) on the GPU, not CPU.** One IP iteration of the stack model (H=90) costs 2.4 s on 6 CPU cores and 31.6 ms on an H100, which is 76× slower on CPU. Doubling CPU cores to 12 only gives 1.27×. On the GPU, cube-lift FPJMR got 33/40 vs 34/40 on CPU (within noise), solved seeds took a median of 19 s against 181 s, and the whole 40-seed arm took 4.4× less row time, even with the GPU shared. The Nov 24 note "CPU ~3× slower per solve, CPU nodes ≈ GPU throughput" is **obsolete** for the current models. Use CPU nodes only for throughput sweeps when no GPU is available.
2. **Run all seeds of an arm in ONE process.** Startup (trace + XLA compile) costs about 1.6 min per planning model on a quiet H100 node and 3.5–6.5 min on a busy one (measured 95 s vs 216 s for the same stack model), and a recipe builds 2–4 models plus the driver's functions. A cold start was 7.5 min (gripper on CPU or GPU) and is up to about 18 min (Allegro, three models, busy node). Tracing is CPU work, so give GPU jobs free cores. Per-seed construction is cached inside a process. Today's queues run 1–2 seeds per process and pay the full startup on every line. Use `SEEDS=a,b,c` (all drivers honour it) or `fast.sh`.
3. **Use the debug lane `scripts/fast.sh`** (section 2) for prototyping. Pick the cheapest mode that answers your question: census, then quick, then short, then full. Confirm winners with `full`.
4. **Set `EXPORT_PATCHED=1`** (`fast.sh` does it). Patched runs no longer re-trace from scratch, startup drops by about 3.5–5.5 min per process, and results are bit-identical (section 3).
5. **Don't time with several jobs on one GPU and compare the numbers to solo runs.** Contention inflated ms/it by up to 3× in this session. Compare arms only when they ran under the same load.
6. Results are a rate: GPU runs differ from CPU runs at roundoff, and paths drift. Compare arms on the same device, using at least 20 seeds or paired seeds.

## 1. Where the time goes (measured 2026-11-30)

Source: the 755 result rows of handoff_2026-11-29_pace, `scripts/prof_iter.py` profiles, and py-spy on a live census (`scripts/spy_agg.py`).

| | per IP iteration | IP its / seed | median seed |
|---|---|---|---|
| gripper (cube/stack/block) on CPU, 6 cores | 1.2–4.4 s (rows); 2.4 s solver only | 600–2400 | 17–50 min (+7.5 min startup) |
| same model on H100, solver only | 31.6 ms exact Hessian / 21.1 ms Gauss-Newton | | |
| Allegro bar on H100, solver only | 72 ms exact / 49 ms GN (stage-1 model 128 / 54, contended) | ~600 | 4–5 min in rows |
| Allegro rows (H200, production) | 190–320 ms | | |

- **CPU runs:** 93% of the main thread is the IP solver itself (py-spy, `results/prof/spy_X1_cpu.raw`). Driver overhead (true-law rollouts 1.6%, re-projection about 1%, dumps under 1%) is negligible, so the fix is the device, not the driver.
- **On CPU the exact dynamics Hessian costs 4× GN** (2408 vs 623 ms/it), and linearize alone is 1.8 s. On GPU the ratio is 1.5×.
- **Allegro on GPU:** production rows spend 3–4× the solver's own iteration cost outside the solver. Where that goes has not been profiled yet (the GPU py-spy of the stack census is in progress; see section 6).
- **Solved runs already stop at success.** The cost is failures running to budget: 654 of 659 CPU rows on 11-29 failed.
- **LPEC:** 17% of CPU hours (65 of 381 h) for 0 solved rows on 11-29; on GPU 10% of time for 1 solve.
- **Restart chains:** of 13 SHK1 restarts, only 1 improved by more than 2%.
- **A failing run cannot be detected early from its metric.** Calibrated on 12,119 historical rows: solved and failing cube runs sit at the same incumbent plateau (about 0.64) and solves arrive by a jump. A stall rule (no 5% improvement for W iterations while the incumbent is above R) kills 3–33% of eventual solves; the best setting still kills 2.8% while saving only 14%. A level threshold at fixed iteration K separates only about 20% of failures. **What works is a budget cap at the q98 of historical iterations-to-solve** (`its_ok`):

| family | cap (IP + LFDDP its) | solves lost | compute saved |
|---|---|---|---|
| cube lift | 900 (q98) / 744 (q95) | 2% / 5% | 48% / 53% |
| cube stack / carry | 1050 / 914 | 2% / 5% | 55% / 59% |
| capsule | 650 / 549 | 2% / 5% | 58% / 62% |
| Allegro | 1100 / 788 | 2% / 5% | 13% / 21% (failures already stop early) |

These caps are calibrated on past recipes. A recipe change that slows discovery shifts them, so re-check with `full` before concluding that an idea doesn't work.

## 2. The debug lane: `scripts/fast.sh`

```
fast.sh <mode> <seed list> <label> <wrapper> [wrapper VAR=val ...]
  census  stop after the first exploration's hand-off (STOP_FIRST=1, STOP_FIRST_MULTI=1): the discovery checkpoint
  quick   LPEC off + ITER_CAP (family default above; override with ITER_CAP=N)        <- default for prototyping
  short   LPEC off (LPEC_MAXR=0)
  full    the recipe unchanged
Every mode: EXPORT_PATCHED=1, all seeds in one process (SEEDS), the caller's RESDIR is forwarded (wrappers hardcode their own).
```
It wraps the existing recipe wrappers, so recipes stay defined in one place: `fpj_range.sh`, `full_khclf.sh`, `census_khclf.sh`, `allegro_abrrs.sh`, or a path such as `scripts/fpjmr.sh` (the cube-lift FPJMR line). Examples (GPU: pass `JAX_PLATFORMS=` because the gripper wrappers force CPU):
```
S=$(seq -s, 40 59); F=mujodico/docs/handoff_2026-11-30_speed/scripts
TASK=GripperCubeLift RESDIR=<dir> bash $F/fast.sh quick $S MYARM $F/fpjmr.sh JAX_PLATFORMS= MEMFRAC=0.25 XFLAGS="--my-flag 1"
TASK=GripperCubeStackSymH RESDIR=<dir> bash $F/fast.sh census 0,1,2,3,4,5 MYC full_khclf.sh HELD_SEL=5 HELD_ROBOT=1 HOLD_ROBOT=1 \
     PLAN_MODEL=GripperCubeStackSymHHeavy100 JAX_PLATFORMS= MEMFRAC=0.25
RESDIR=<dir> bash $F/fast.sh quick 40,41,42,43 MYA allegro_abrrs.sh FEFF=1 MEMFRAC=0.1
DRYRUN=1 ... prints the command.
```
Measured cost of the lane (cube-lift FPJMR, seeds 40–79, H100 shared with 2–4 other runs, `results/cube/full.jsonl`):

| arm (s40–79) | solved | sum of row times | solved seeds: median / max | failed seeds: median |
|---|---|---|---|---|
| CPU baseline (nx FPJMR, 11-27) | 34/40 | 16438 s | 181 / 699 s | 1172 s |
| G0 `full` on GPU | 33/40 | 3719 s (4.4× less) | 19 / 102 s | 386 s |
| G3 `quick` on GPU | 31/40 | 2070 s (7.9× less; 1.8× less than G0) | 18 / 52 s | 128 s |

Row times exclude process startup: about 7.5 min once per arm, since all 40 seeds share one process.
G3 vs G0 differ on 4 seeds (G3 lost s53, s55, s68 and won s71). This is GPU run-to-run drift, not the lane: no G0 solve used an accepted LPEC round or needed more than 900 iterations, and only s68 ended on the cap in G3 (G0 solved it at 466 total iterations, so G3's path had already diverged). Treat a 2–3/40 difference between arms as noise; use paired seeds and at least 2 runs for close calls.
A whole 40-seed cube-lift `quick` arm on one GPU is about 35 min of solving plus about 8 min of startup, against about 4.6 h of CPU row time plus startup for every 1–2 seeds today.

For discovery questions (does the first exploration find the contact mode?), use `census`. It costs one first exploration per seed. Classify with the existing tools: `handoff_2026-11-29_pace/scripts/classify_pace.py` (stack CARRY/PUSH/NONE), and `handoff_2026-11-25_mech/scripts/cx/an_feas.py` (feasible straddles; under S2 the seeds with a feasible stage-1 straddle solved 17/18, the others 3/22). Census needs `DUMP_KINDS=ip DUMP=<path>_{seed}.pkl` for the classifiers.

## 3. Code changes (all opt-in, default behaviour unchanged; backups in results/)

| file | change | switch |
|---|---|---|
| `handoff_2026-11-25_mech/scripts/plfv_dump.py` | after the patches, if `EXPORT_PATCHED=1`: restore `IPPAS_EXPORT` and salt the export fingerprint (`scripts/export_salt.py`) with the sources of all loaded docs/ modules + driver, task + flags (minus `--from-us`/`--init-plan`), and the env minus host/job variables | `EXPORT_PATCHED=1`, optional `EXPORT_DIR=` |
| `handoff_2026-11-22/scripts/hs_export.py` | temp file name gets the thread id (concurrent LPEC rounds exported the same function and crashed with FileNotFoundError on `os.replace`; never seen before because patched runs had the cache off) | always (harmless) |
| `lfddp_v_dump_rs.py`, `lfddp_v_dump_rp.py` | `ITER_CAP=N`: the round stops when IP + LFDDP iterations reach N (reason `itercap`), LPEC rounds skipped | `ITER_CAP` |
| `lfddp_v_dump_rp.py` (LFV=dumprp, used by FPJMR) | now honours `LPEC_MAXR` like `dumprs` (it silently ignored it before) | `LPEC_MAXR` |

EXPORT_PATCHED check (stack census, seed 14, CPU, `results/export_test/summary.txt`): all four variants give bit-identical `r_inc 5.800389474351786, ip_its 420`. Under equal load, X2 (today: export off, warm XLA cache) took 995 s, X4 (warm export, cold XLA cache = a new node) 793 s, and X3 (both warm) 658 s. X1, cold and alone, took 903 s. **Tracing, not XLA compile, is most of startup**, and the export removes it. One config writes about 8 export files (7 MB) and about 19 XLA-cache files (33 MB).
Not covered by the salt: non-Python data files read by a patch (none known). If you add a patch that reads such a file, put its hash in an env var, or set `EXPORT_PATCHED=0`.

Export location: the default is node-local (`/tmp/$USER/mujodico_ippas/export`). To share across nodes use `EXPORT_DIR=/storage/.../export_cache`; it is small, but scratch is at 89% of its file quota (891k of 1M files), so clean it now and then. Keep the XLA cache node-local (the 11-29 shared cache hit the file quota).

## 4. Per-iteration levers (part B)

| lever | measured | status |
|---|---|---|
| GPU instead of CPU (gripper) | 76× per IP iteration; 10–20× per solved seed end to end | **adopt now** |
| more CPU cores (6 → 12) | 1.27× | don't bother |
| Gauss-Newton in the first exploration (`--ip-hess 0`; cycles already use GN via `--ip-hess-cycle 0`) | CPU 3.9×, GPU 1.5× (gripper), 1.5–2.4× (Allegro) per iteration | **rejected**: cube-lift G1 solved 1/8 vs G0 6/8 on the same seeds (s40–47; 6 seeds lost, 1 won), and its failures ran longer (median 498 s), so it was slower end to end too. The exact dynamics curvature is part of what makes discovery work. Stopped after 8 seeds. |
| coarse time (dt×2, H/2; `PROF_DT=2 prof.sh`) | solo H100: 23.6 ms/it at H=45 vs 31.0 at H=90 (1.3×; GN 17.4 vs 20.3); compile unchanged (93 vs 95 s). The GPU iteration is launch-bound, not horizon-bound. | **not worth it**: a formulation change for 1.3× |
| float32 / kkt32 | 11-21: no gain after GN, more solves needed | rejected (earlier) |
| early abandon on stall / level | kills 3–33% of solves (section 1) | rejected; use ITER_CAP |

## 5. Toward under 1 min per solve

On the GPU a solved cube-lift seed already takes 10–50 s. The remaining cost is (a) failures, which ITER_CAP bounds at about 900 iterations, roughly 1–2 min on GPU; (b) startup, 7–18 min per process, which EXPORT_PATCHED with a shared export dir reduces mostly to XLA compile, and a persistent worker or warm node removes entirely; and (c) Allegro's 3–4× driver overhead on GPU (unprofiled). The stack tasks are discovery-limited (1–3 of 50 seeds carry), and no speedup changes that.

## 6. Run status (all finished 2026-11-30 02:15; H100 job 7420476 released)

- DONE: `results/cube/full.jsonl` has G0 (full, 40), G3 (quick, 40) and G1 (GN, 8, stopped); see section 2 and section 4. Logs in `results/cube/logs/`. A first G0/G1 attempt crashed on the hs_export race, and G2 (meant as LPEC off) silently ran LPEC on dumprp; both are set aside in `results/cube/crashed/`.
- DONE: stack census on GPU (X5, seed 14): 842 s wall under 4-way GPU sharing (453 s startup, a lazy compile partway through, then 420 IP its); `r_inc` 5.80034 vs CPU 5.80039 (device roundoff, same outcome). **For one seed, GPU ≈ CPU (842 vs 903 s) because compile dominates; the GPU only pays off with many seeds per process.**
- `results/prof/spy_X5_gpu.raw` (py-spy of the stack census on GPU, X5) is **inconclusive for steady state**: 88% of its 3 min is trace/compile inside `ExportedHomotopyIpPas.start`, i.e. a lazy compile partway through the run (most likely the BLUR_SCHED switch to the stage-2 model in the first exploration). Compile cost therefore also lands partway through runs, not only at startup. The GPU driver overhead (Allegro rows at 3–4× the solver's cost) still needs a sample taken well after the first exploration, e.g. `spy_when_iterating.sh` started about 15 min into an Allegro `quick` run.
- DONE: solo coarse-time profile (`results/prof/stack_gpu_solo.txt`, `stack_gpu_dt2_solo.txt`); see section 4.
- OPEN: where Allegro's 3–4× GPU driver overhead goes (needs a steady-state py-spy, see the X5 note above).

## 7. Files

scripts/: `fast.sh` (debug lane), `fpjmr.sh` (cube-lift FPJMR line), `export_salt.py`, `prof_iter.py` + `prof.sh` (per-iteration profiler under a recipe's patch env: `prof.sh stack|lift|allegro cpu|gpu [seed] [n_its] [margins]`), `spy_when_iterating.sh` + `spy_agg.py` (py-spy a live run; binary in tools/py-spy), `export_test.sh`, `cube_arms.sh`, `gpu_census.sh`.
results/: `prof/` (profiles, py-spy), `export_test/`, `cube/`, `*.bak` (pre-change copies of plfv_dump.py, hs_export.py, both drivers).
