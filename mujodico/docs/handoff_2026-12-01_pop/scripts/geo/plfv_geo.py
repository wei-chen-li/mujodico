"""plfv_dump.py (handoff_2026-11-25_mech, unchanged) with geo_tasks registered just before the driver runs (as plfv_r2p.py)."""
import os, sys, runpy
HERE = os.path.dirname(os.path.abspath(__file__))
DUMP = os.path.join(HERE, '..', '..', '..', 'handoff_2026-11-25_mech', 'scripts', 'plfv_dump.py')
_run0 = runpy.run_path


def _run(path, *a, **k):
    if os.path.basename(path).startswith('lfddp'):
        sys.path.insert(0, HERE)
        import geo_tasks  # noqa: F401
    return _run0(path, *a, **k)


if os.environ.get('MODE_SCHED'):   # mode-fixed contact schedule in the lifted-IP explorations (auto/mode_patch.py)
    sys.path.insert(0, os.path.join(HERE, '..', 'auto'))
    import mode_patch
    mode_patch.enable()
    print('MODE: schedule', os.environ['MODE_SCHED'], flush=True)
runpy.run_path = _run
sys.argv[0] = DUMP
_run0(DUMP, run_name='__main__')
