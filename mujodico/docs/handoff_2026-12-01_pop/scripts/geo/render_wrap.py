"""render_r2p.py with the hard 2D task variants registered (FingersSphere2dRandomizedHard etc.)."""
import sys, runpy
sys.path.insert(0, 'mujodico/docs/handoff_2026-11-14/followup/scripts')
import hard_tasks  # noqa: F401  (registers into benchmark_ippas._EXTRA_TASKS)
for _d in ('handoff_2026-11-23_bench','handoff_2026-11-25_mech','handoff_2026-11-27_diag','handoff_2026-11-28_fixes','handoff_2026-11-29_tools','handoff_2026-11-30_allegro'):
    sys.path.insert(0, f'mujodico/docs/{_d}/scripts')
sys.path.insert(0, 'mujodico/docs/handoff_2026-12-01_pop/scripts/geo')
import geo_tasks  # noqa: F401  (AllegroPenBoardLift20)
sys.argv = ['render_r2p.py'] + sys.argv[1:]
runpy.run_path('mujodico/docs/handoff_2026-12-01_pop/scripts/render_r2p.py', run_name='__main__')
