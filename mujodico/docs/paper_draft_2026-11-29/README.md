# Paper drafts, 2026-11-29

| Path | What |
|---|---|
| `full/` | Full working draft (long form). Revised from `../paper_draft_2026-11-28/` with the method and results through round 3b (2026-11-28/29). `full/main.tex` inputs `sec_*.tex`. |
| `rss/main.tex` | 8-page RSS-style draft, one file. It uses an IEEEtran two-column layout as a stand-in. To submit, move the body into the official RSS class; the section structure, figures and `\cite` keys carry over. |
| `figs/` | All figures (PDF for LaTeX, PNG for preview). Both drafts read them via `\graphicspath{{../figs/}}`. |
| `scripts/` | Figure generators and the static TeX check. |

Neither draft has been compiled, because PACE has no TeX. `scripts/texcheck.py <main.tex>` checks:
- balanced braces;
- matching `\begin`/`\end`;
- every ref has a label;
- every cite has a bibitem;
- every figure file exists.

It also prints a rough word count. Rough length budget for the RSS draft: about 7.6k words including captions and tables, with 7 figures, 2 tables and 1 algorithm. Check the page count after the first real compile.

## Figures and their sources

All rollouts are open-loop executions of stored plans under the unsmoothed ("true") law, via `simtools.sim_true`.

| Figure | Script | Source data |
|---|---|---|
| `strip_cubelift` | `render_all.py cubelift` | Cube lift, unseen seed 42. S2 = `handoff_2026-11-25_mech/results/cx/plans/FS2_*_42.npz` (0.535). Ours = `.../nx/plans/FPJMR_*_42.npz` (0.0007). |
| `strip_tpush` | `render_all.py tpush` | PushT2dHard seed 0: PLF (`handoff_2026-11-22/results/hard/plans`) vs V14 (`.../vcycle/plans`). |
| `strip_pen` | `render_all.py pen` | AllegroPen: PLF vs V14p1. |
| `strip_gstack` | `render_all.py gstack` | G2SHR seed 0, held grasped stack (`handoff_2026-11-28_fixes/results/cpu2/plans`). |
| `strip_allegrobar` | `render_all.py allegrobar` | ABRR seed 5, held Allegro bar lift (`.../gpu2/plans`). |
| `iterates` | `fig_iterates.py` | Discovery iterates, seed 5. Panels: PA (capsule, `cx`), CT0 (true normals, `dg`), GW1 (blend only, `rg`), CPJM (full discovery model, `cx`). |
| `pert_law` | `fig_plots.py law` | `solver_sap_util.hunt_crossley_normal_impulse` with the gripper constants: k = 11080 N/m (efc_k x 100), dt 0.05, eps_ref 0.002, margin 1 cm. |
| `pert_normals` | `fig_plots.py normals` | Eq. (blend) evaluated on a ring of points around a box. |
| `pert_acq` | `fig_plots.py acq` | a_j = mu / (R_jj range^2), mu = 1e-3, from the GripperCubeLift and AllegroBarLift task objects. |
| `pert_schedule` | `fig_plots.py schedule` | Discovery schedules (cube M03 0-320; Allegro ramp x100 160 its, x10 100 its). |
| `census` | `fig_plots.py census` | `handoff_2026-11-25_mech/results/cx/census_table.txt`: GW1, CJ01, CI10, CM03, CPJM. |
| `results_bars` | `fig_plots.py results` | Counts from the result tables: PLF vs V14 on seeds 0-5; capsule V15/A*/PA; cube S2/FJ/FPJM/FPJMR, seen and unseen. |
| `cycles` | `fig_plots.py cycles` | V14 PushT2dHard seed 0 (`handoff_2026-11-22/results/vcycle/final.jsonl`): incumbent true goal at the start of cycles 1-4 (1.901, 1.407, 0.065, 0.017), then final 0.0045. |
| `plateau` | `fig_plots.py plateau` | `handoff_2026-11-28_r3` NOTES section 1 (plateau.py, s4). |

To regenerate a figure:

```bash
source pace_env.sh
cd mujodico/docs/paper_draft_2026-11-29/scripts
../../../../.venv/bin/python fig_plots.py
../../../../.venv/bin/python render_all.py cubelift tpush pen gstack allegrobar
```
