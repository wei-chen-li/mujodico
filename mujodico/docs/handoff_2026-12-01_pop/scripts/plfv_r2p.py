"""plfv_dump.py (handoff_2026-11-25_mech, unchanged) plus R2P additions applied just before the driver runs:
r2p_tasks (clock task variants) and, with PROX_RHO > 0, prox_patch. Same arguments as plfv_dump.py."""
import os, sys, runpy
HERE = os.path.dirname(os.path.abspath(__file__))
DUMP = os.path.join(HERE, '..', '..', 'handoff_2026-11-25_mech', 'scripts', 'plfv_dump.py')
_run0 = runpy.run_path


def _run(path, *a, **k):
    if os.path.basename(path).startswith('lfddp'):
        sys.path.insert(0, HERE)
        import r2p_tasks  # noqa: registers *Clk tasks
        if float(os.environ.get('PROX_RHO', '0') or 0) > 0:
            os.environ['IPPAS_EXPORT'] = ''
            import prox_patch
            prox_patch.apply()
            print('PROX: rho', prox_patch.RHO, 'reference', os.environ.get('PROX_US'), flush=True)
    return _run0(path, *a, **k)


runpy.run_path = _run
sys.argv[0] = DUMP
_run0(DUMP, run_name='__main__')
