"""persist_generic.py with the tool-task variants registered.  usage: persist_tools.py <plans dir> <label> <task> <a:b>"""
import os, sys, runpy
H = os.path.dirname(os.path.abspath(__file__)); R = os.path.join(H, '..', '..')
for p in ('handoff_2026-11-23_bench/scripts', 'handoff_2026-11-25_mech/scripts', 'handoff_2026-11-27_diag/scripts', 'handoff_2026-11-28_fixes/scripts', 'handoff_2026-11-29_tools/scripts'):
  sys.path.insert(0, os.path.join(R, p))
import bench_tasks, mech_tasks, diag_tasks, fix_tasks, tool_tasks  # noqa
sys.argv = [os.path.join(R, 'handoff_2026-11-28_fixes/scripts/persist_generic.py')] + sys.argv[1:]
runpy.run_path(sys.argv[0], run_name='__main__')
