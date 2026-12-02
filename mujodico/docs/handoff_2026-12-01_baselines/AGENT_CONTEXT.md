# Shared context for the baseline implementations (2026-12-01)

Repo root: `/storage/ice1/5/3/gchou3/mujodico-dev/mujodico_transfer_2026-11-24/mujodico-main-dev` (call it ROOT).
Python: `ROOT/.venv/bin/python` (jax 0.11.2, mujoco 4.0.0, casadi 3.8.2 with bundled IPOPT, scipy, clarabel, gurobipy).
Always `cd ROOT && source pace_env.sh && export JAX_PLATFORMS=cpu` first (this login node has no GPU).
Folder for this work: `ROOT/mujodico/docs/handoff_2026-12-01_baselines/` (call it BL): `scripts/`, `results/`, `logs/`.

## Harness (already written, tested)
- `BL/scripts/bl_common.py`: `make_task(name, seed)` (all task names of the paper), `judge(name, seed, us)` = honest
  true-law judge (TGATE 0.5 mm true law only + consistent SAP true step), at dt and dt/2; `rollout_true(task, us)`;
  `task_cost(task)`; `SUITES` (paper task sets); `write_row` (plans stored inline, base64).
  Success = r <= 0.01 (r_T, or r_H held over the last 5 steps for Gripper*/AllegroBarLift*); robust = also at dt/2.
- `BL/scripts/run_baseline.py --method <module> --task <Task> --seeds 0,1 --label L --out BL/results/L.jsonl --opt k=v`.
  A method is `BL/scripts/methods/<name>.py` defining `make(task_name, opts) -> obj` with
  `obj.solve(task, seed) -> dict(us=(N, nu) controls in the task's convention, info=JSON-able dict)`.
  Example: `methods/lms_ippas.py`.
- Controls: `task.u_bounds`, `task.horizon`, `task.model.opt.timestep`. Tasks are `mujodico.examples.tasks.Task`
  dataclasses (model, horizon, x_0, x_goal, Q, Qf, u_ref, R, quaternion_w_idxs).
  Push tasks: PushBox2d (`mujodico/examples/tasks/push_box_2d.py`, H=80, dt 0.05), PushT2dHard
  (`mujodico/docs/handoff_2026-11-22/scripts/extra_tasks.py`, H=140, dt 0.05; the pusher is a frictionless sphere
  r = 0.03 driven by velocity commands, see `mujodico/docs/handoff_2026-12-01_pop/NOTES.md` for the T geometry).
- An existing transfer from an abstract pusher/slider plan to MuJoCo pusher commands, with a closed-loop tracker under
  the true law recorded as open-loop controls: `mujodico/docs/handoff_2026-12-01_pop/scripts/xfer_pusht.py`. Reuse it
  (import / copy its functions) for any planar-pushing baseline whose output is a pusher path + slider poses.

## Rules
- Do NOT edit the `mujodico` package (`ROOT/mujodico/{mjx,trajopt,examples}`) or other handoff folders. Put all code
  in `BL/scripts/`, all notes in `BL/NOTES_<method>.md`.
- Official code goes under `/storage/ice1/5/3/gchou3/ext_baselines/<repo>` (clone there). Scratch storage is at ~92%
  of its 1M FILE-COUNT quota: keep installs lean (no conda; prefer wheels; delete build trees you don't need; report
  the file count you added with `find <dir> | wc -l`). If an install needs > ~20k files, stop and report instead.
  Separate venvs, if needed, go under `/storage/ice1/5/3/gchou3/ext_baselines/venvs/` (`--system-site-packages` off).
  The home dir is near quota too; set `PIP_CACHE_DIR=/tmp/$USER/pipcache`.
- MOSEK license: `~/mosek/mosek.lic` (set `MOSEKLM_LICENSE_FILE` if needed). Gurobi: via pace_env.sh.
- No SLURM submissions; run only small CPU smoke tests on this node (a few seeds, keep each run < ~30 min, use
  `timeout`). Other sessions share this node's memory; keep RSS < ~8 GB.
- Fidelity: use the official implementation and the paper's hyperparameters where they exist. Every place where you
  had to adapt (model mismatch, task translation, budgets) goes in your NOTES file as an explicit deviation list.
  Don't tune the baseline on our success metric beyond what the paper's protocol allows; do report what you tried.
- Report honestly: if something can't be made to work, say exactly what and why.
