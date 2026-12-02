"""Run PLF-V (handoff_2026-11-22/scripts/lfddp_v.py, unmodified) on the benchmark tasks:
registers bench_tasks in benchmark_ippas._EXTRA_TASKS, then executes lfddp_v.py as __main__.
usage: [FFM=0.05] plfv.py <Task> <a:b> <label> <out.jsonl> [lfddp_v flags]   (FFM: planning far-field margin, default 0.01)"""
import os, sys, runpy
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
LF = os.path.join(HERE, '..', '..', 'handoff_2026-11-22', 'scripts', 'lfddp_v.py')
if os.environ.get('LFV') == 'bench':   # the bench copy (open-loop forward-pass option)
  LF = os.path.join(HERE, 'lfddp_v_bench.py')
elif os.environ.get('LFV') == 'next':   # staged edit of the bench copy (smoke tests before it replaces lfddp_v_bench.py)
  LF = os.path.join(HERE, 'lfddp_v_bench_next.py')
sys.argv = [os.path.abspath(LF)] + sys.argv[1:]
if '--par-ls' in sys.argv and sys.argv[sys.argv.index('--par-ls') + 1] != '0':   # as lfddp_v.py, before jax import
  os.environ['XLA_FLAGS'] = (os.environ.get('XLA_FLAGS', '') + ' --xla_force_host_platform_device_count=16').strip()
if os.environ.get('FULLLAW') == '1':   # lift every constraint force (fulllaw_patch v2); revertible: unset FULLLAW
  os.environ['IPPAS_EXPORT'] = ''      # the on-disk export cache is keyed on the package source, not on this patch
  import fulllaw_patch
  fulllaw_patch.apply()
  print('fulllaw patch v2 applied', flush=True)
if float(os.environ.get('REACH_W', '0') or 0) > 0:   # contact-graph reach term in the planning stage cost (2026-11-24)
  os.environ['IPPAS_EXPORT'] = ''
  sys.path.insert(0, os.path.join(HERE, '..', '..', 'handoff_2026-11-24_pace', 'scripts'))
  import reach_patch
  reach_patch.apply()
if float(os.environ.get('CLOSURE_W', '0') or 0) > 0:   # closure (soft force-closure) term in the planning stage cost (2026-11-24)
  os.environ['IPPAS_EXPORT'] = ''
  sys.path.insert(0, os.path.join(HERE, '..', '..', 'handoff_2026-11-24_pace', 'scripts'))
  import closure_patch
  closure_patch.apply()
if float(os.environ.get('FFSQ_K0', '0') or 0) > 0:   # coupled far-field friction (squeeze at a distance) in the smoothed law (2026-11-24)
  os.environ['IPPAS_EXPORT'] = ''
  sys.path.insert(0, os.path.join(HERE, '..', '..', 'handoff_2026-11-24_pace', 'scripts'))
  import ffsq_patch
  ffsq_patch.apply()
if float(os.environ.get('SMOOTH_JV', '0') or 0) > 0 or float(os.environ.get('SMOOTH_KAPPA', '0') or 0) > 0 or float(os.environ.get('SMOOTH_OV', '0') or 0) > 0:   # refinement smoothness costs (2026-11-24)
  os.environ['IPPAS_EXPORT'] = ''
  sys.path.insert(0, os.path.join(HERE, '..', '..', 'handoff_2026-11-24_pace', 'scripts'))
  import smooth_patch
  smooth_patch.apply()
if float(os.environ.get('ROUND_G', '0') or 0) > 0 or float(os.environ.get('ROUND_GJ', '0') or 0) > 0:   # shape rounding (HANDOFF_model_homotopy.md A)
  os.environ['IPPAS_EXPORT'] = ''
  sys.path.insert(0, os.path.join(HERE, '..', '..', 'handoff_2026-11-24_pace', 'scripts'))
  import round_patch
  round_patch.apply()
if float(os.environ.get('VISC_BETA', '0') or 0) > 0 or float(os.environ.get('VISC_BETAJ', '0') or 0) > 0:   # planning-only object viscosity (B, E-B2)
  os.environ['IPPAS_EXPORT'] = ''
  sys.path.insert(0, os.path.join(HERE, '..', '..', 'handoff_2026-11-24_pace', 'scripts'))
  import visc_patch
  visc_patch.apply()
if float(os.environ.get('PLAN_INERTIA', '1') or 1) != 1.0 or os.environ.get('PLAN_MODEL'):   # planning-only object responsiveness (2026-11-25)
  os.environ['IPPAS_EXPORT'] = ''
  sys.path.insert(0, os.path.join(HERE, '..', '..', 'handoff_2026-11-24_pace', 'scripts'))
  import support_patch
  support_patch.apply()
if os.environ.get('TGATE') or os.environ.get('TRUE_STEP'):   # 2026-12-01 (handoff_2026-11-30_liftstack, NOTES.md): opt-in law validity fixes
  os.environ['IPPAS_EXPORT'] = ''
  sys.path.insert(0, os.path.join(HERE, '..', '..', 'handoff_2026-11-30_liftstack', 'scripts'))
  if os.environ.get('TGATE'):   # TGATE=<m_t mm>: no friction direction across a gap (true AND planning law)
    import tgate_patch
    tgate_patch.enable(float(os.environ['TGATE']) * 1e-3)
    print('TGATE: friction gated beyond', os.environ['TGATE'], 'mm', flush=True)
  if os.environ.get('TRUE_STEP') == 'sap':   # true step = SAP's own velocity (no readout jumps)
    import truestep_patch
    truestep_patch.enable()
    print('TRUE_STEP: SAP-velocity true step', flush=True)
import bench_tasks  # noqa: registers the tasks
if os.environ.get('FFM'):   # planning-model far-field margin override (process-local; the true-law judge does not use LMS_KW)
  sys.path.insert(0, os.path.dirname(os.path.abspath(LF)))
  import reloc_lms
  reloc_lms.LMS_KW['far_field_margin'] = float(os.environ['FFM'])
  print('far_field_margin override:', reloc_lms.LMS_KW['far_field_margin'], flush=True)
runpy.run_path(os.path.abspath(LF), run_name='__main__')
