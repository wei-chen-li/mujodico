# Moving mujodico-main-dev to a new computer

Packed 2026-11-24 from the source workstation (Ubuntu 24.04, RTX 5070 Ti 16 GB, driver 595.99).

## What's in this folder

| Path | Contents |
|---|---|
| `mujodico-main-dev/` | The whole repo working tree, including `.git` (history; `master` at `373ea67`, the benchmark commit `b36ac70` on branch `dev_hierarchical`) and all uncommitted and untracked files exactly as they were on disk |
| `env/requirements_freeze.txt` | Every Python package the project imported on the source machine, pinned (one combined list, see below) |
| `env/versions.txt` | Python, jax, MuJoCo, Gurobi, GPU and OS versions on the source machine |
| `claude_memory/` | Claude Code's project memory notes for this repo (optional, see the last section) |
| `relocate.sh` | Rewrites hard-coded absolute paths if you unpack to a different location |

### Not included

- `.venv/`: virtual environments don't move between machines. Rebuild it from `env/requirements_freeze.txt`.
- `mujodico/docs/handoff_2026-11-23_bench/results/logs/`: 746 MB of raw solver logs. Every result row is also in the `results/*.jsonl` files, which are included.
- `MUJOCO_LOG.TXT` (MuJoCo warning log).
- Most of the benchmark reruns that were still running when this was packed (label `V15T`, written to `results/table.jsonl`, started 2026-11-24 09:19). The copy holds only the first few rows; copy `table.jsonl` and `results/plans/V15T_*` over again once those runs finish.

### Git state

`master` is at `373ea67`; the hard-task benchmark commit `b36ac70` is on branch `dev_hierarchical` (in the checked-out `master` that folder shows as untracked). The working tree also has changes that were never committed. They are in this copy, so nothing is lost, but `git status` will list them:

- Modified tracked files:
  - `mujodico/examples/methods/{ippas_lifted_multiple_shooting,transcription_lifted_multiple_shooting,util}.py`
  - `mujodico/examples/tasks/{__init__,fingers_sphere_2d}.py`
  - `mujodico/trajopt/_src/transcriptions.py`
  - `mujodico/trajopt/_src/fatrop_ref/ippas.py`
  - some tracked `__pycache__` files
- Untracked:
  - `mujodico/docs/handoff_2026-11-22/` (scripts and results, including `lfddp_v.py` and the PLF-V drivers the benchmark imports)
  - `mujodico/docs/handoff_2026-11-14/`
  - `mujodico/docs/writeup_2026-11-17/`, the LaTeX build files in `mujodico/docs/writeup_2026-11-23/`, and `mujodico/docs/meeting_2026-10_contact-planning-MPCC.pptx`
  - `mujodico/trajopt/_src/face_ff.py`

The benchmark scripts depend on the untracked `handoff_2026-11-22/scripts`. Commit or keep that folder.

## Setup

### 1. Unpack

Put `mujodico-main-dev/` at the same path as before if you can: `/home/gchou/PycharmProjects/mujodico-main-dev`. About 160 references in `.py` and `.sh` files use that absolute path.

If it lives somewhere else, run this once:

```bash
./relocate.sh /path/to/mujodico-main-dev
```

### 2. Python environment

On the source machine the project venv was layered:
- `mujodico-main-dev/.venv` had a `.pth` file pointing at another project's venv (`ho_chance_sls_complete_experiments_baselines/.venv`), which supplied jax and most packages;
- a second `.pth` file put the repo root on the path.

`env/requirements_freeze.txt` is the combined list, so one venv is enough:

```bash
cd /path/to/mujodico-main-dev
python3.12 -m venv .venv
.venv/bin/pip install -U pip
.venv/bin/pip install -r /path/to/env/requirements_freeze.txt
# make `import mujodico` work from anywhere (the package is used from the repo root, not pip-installed)
echo "$PWD" > .venv/lib/python3.12/site-packages/_mujodico_dev.pth
```

- **Python:** 3.12. The source used 3.12.3.
- **GPU:** jax 0.11.2 with the CUDA 13 plugin (`jax-cuda13-plugin`, `nvidia-*` wheels). The NVIDIA driver must support CUDA 13; the CUDA wheels come in through pip, so no system CUDA toolkit is needed. Check with:
  ```bash
  .venv/bin/python -c "import jax; print(jax.devices())"
  ```
  It should list a `CudaDevice`.
- **MuJoCo:** 4.0.0 from pip. The repo carries its own MJX fork under `mujodico/mjx`.
- **Gurobi:** `gurobipy` 13.0.3. The LPEC steps (`--lpec` in the V15 flag sets) need a real license on the new machine (for example an academic license via `grbgetkey`). The pip wheel's built-in license is size-limited.
- **Rendering:** GIF scripts use offscreen rendering. Run them with `MUJOCO_GL=egl`.

### 3. Check that it works

Run from `mujodico-main-dev/`:

```bash
# CPU only, a few minutes: rebuilds the benchmark models and replays the scripted solutions under the true law.
# Expect "witness metric ... plane [...]" values below 0.01.
JAX_PLATFORMS=cpu .venv/bin/python mujodico/docs/handoff_2026-11-23_bench/scripts/check_table.py AllegroPenBoard,GripperCubeLift

# GPU, under a minute after compilation: one PLF-V solve; the row goes to results/smoke.jsonl
mujodico/docs/handoff_2026-11-23_bench/scripts/run_plfv.sh GripperCubeLiftGrasped 0:1 smoke smoke.jsonl
```

`run_plfv.sh` caps jax at 25% of GPU memory by default; set `MEMFRAC` to change that. It also sets `OPENBLAS_NUM_THREADS=1`, which makes the Allegro-hand tasks about 80x faster per backward pass. Allegro-hand tasks need `MEMFRAC=0.6` on a 16 GB card. Run one Allegro job at a time.

## Where to start reading

- `mujodico/docs/handoff_2026-11-23_bench/HANDOFF_bench.md`: the hard-task benchmark. §5.7 covers why far-start pick tasks fail; §5.8 covers the table-contact fix and the OpenBLAS finding.
- `mujodico/docs/handoff_2026-11-22/`: the PLF-V solver (`scripts/lfddp_v.py`) and the ladder-search handoffs.

## Claude Code memory (optional)

`claude_memory/` holds the notes Claude Code kept about this project. To carry them over, copy them into the memory folder for the new project path. The folder name is the absolute path with `/` replaced by `-`:

```bash
D=~/.claude/projects/$(echo /path/to/mujodico-main-dev | tr / -)/memory
mkdir -p "$D" && cp claude_memory/*.md "$D"/
```

For the original path that gives `~/.claude/projects/-home-gchou-PycharmProjects-mujodico-main-dev/memory`. Some notes name absolute paths from the source machine.
