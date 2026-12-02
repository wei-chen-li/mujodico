"""classify.py with every task-variant module (incl. loc_tasks) registered.  usage: same as classify.py"""
import os, sys, runpy
H = 'mujodico/docs'
for d in ('handoff_2026-11-23_bench/scripts', 'handoff_2026-11-24_pace/scripts', 'handoff_2026-11-22/scripts', 'handoff_2026-11-14/followup/scripts',
          'handoff_2026-11-25_mech/scripts', 'handoff_2026-11-27_diag/scripts', 'handoff_2026-11-28_fixes/scripts', 'handoff_2026-11-28_r3/scripts',
          'handoff_2026-11-29_local/scripts', 'handoff_2026-11-29_pace/scripts'):
  sys.path.insert(0, os.path.join(H, d))
os.environ['JAX_PLATFORMS'] = 'cpu'
import bench_tasks, mech_tasks, diag_tasks, fix_tasks, r3_tasks, loc_tasks, pace_tasks  # noqa
sys.argv = [os.path.join(H, 'handoff_2026-11-27_diag/scripts/classify.py')] + sys.argv[1:]
runpy.run_path(sys.argv[0], run_name='__main__')
