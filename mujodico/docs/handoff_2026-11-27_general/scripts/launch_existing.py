"""Existing driver plus process-local experimental patches; shared sources untouched."""
import os,sys
from pathlib import Path
HERE=Path(__file__).resolve().parent
old=HERE.parents[1]/'handoff_2026-11-25_mech'/'scripts'/'plfv_dump.py'
sys.path.insert(0,str(HERE))
source=old.read_text()
injection=''
if os.environ.get('GENERAL_INERTIA_FIX')=='1':
    injection+='from general_solver import fix_initial_inertia\nfix_initial_inertia()\n'
if os.environ.get('GENERAL_RESTORE')=='1':
    injection+='import restore_patch\nrestore_patch.apply()\n'
if os.environ.get('GENERAL_REACH'):
    injection+='import reach_law\nreach_law.setup(bench_tasks.TASKS[sys.argv[1]](0), reach=float(os.environ["GENERAL_REACH"]), cap=float(os.environ.get("GENERAL_CAP", "1")))\n'
source=source.replace("runpy.run_path(os.path.abspath(LF), run_name='__main__')",
                      injection+"runpy.run_path(os.path.abspath(LF), run_name='__main__')")
namespace=dict(__file__=str(old),__name__='__main__')
exec(compile(source,str(old),'exec'),namespace)
