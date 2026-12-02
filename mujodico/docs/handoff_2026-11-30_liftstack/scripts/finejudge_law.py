"""finejudge.py (handoff_2026-11-29_pace) under the fixed law: TGATE (TGATE_SCOPE from env, default true) + TRUE_STEP=sap.
usage: finejudge_law.py <plans dir> <n> <label>:<Task>:<seeds> ...   (env FJ_TC, HELD_K as finejudge.py)"""
import os, sys
sys.path.insert(0, 'mujodico/docs/handoff_2026-11-30_liftstack/scripts')
os.environ.setdefault('JAX_PLATFORMS', 'cpu'); os.environ['IPPAS_EXPORT'] = ''
import tgate_patch, truestep_patch
tgate_patch.enable(float(os.environ.get('TGATE', '0.5')) * 1e-3, os.environ.get('TGATE_SCOPE', 'true'))
truestep_patch.enable()
print('law: TGATE', os.environ.get('TGATE', '0.5'), 'mm scope', tgate_patch.SCOPE, '+ TRUE_STEP', flush=True)
sys.argv = ['finejudge.py'] + sys.argv[1:]
exec(open('mujodico/docs/handoff_2026-11-29_pace/scripts/finejudge.py').read())
