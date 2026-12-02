"""Run PLF-V (handoff_2026-11-22/scripts/lfddp_v.py, unmodified) on the benchmark tasks:
registers bench_tasks in benchmark_ippas._EXTRA_TASKS, then executes lfddp_v.py as __main__.
usage: [FFM=0.05] plfv.py <Task> <a:b> <label> <out.jsonl> [lfddp_v flags]   (FFM: planning far-field margin, default 0.01)"""
import os, sys, runpy
_EXPORT0 = os.environ.get('IPPAS_EXPORT')   # 2026-11-30 EXPORT_PATCHED=1: restored after the patches (export_salt.py)
MECH = os.path.dirname(os.path.abspath(__file__))
HERE = os.path.join(MECH, '..', '..', 'handoff_2026-11-23_bench', 'scripts')
sys.path.insert(0, HERE)
LF = os.path.join(HERE, '..', '..', 'handoff_2026-11-22', 'scripts', 'lfddp_v.py')
if os.environ.get('LFV') == 'bench':   # the bench copy (open-loop forward-pass option)
  LF = os.path.join(HERE, 'lfddp_v_bench.py')
elif os.environ.get('LFV') == 'dump':   # instrumented copy (2026-11-25 mech)
  LF = os.path.join(MECH, 'lfddp_v_dump.py')
elif os.environ.get('LFV') == 'dumprx':   # 2026-11-26 staged edit of the dump copy (--reexplore), before it replaces lfddp_v_dump.py
  LF = os.path.join(MECH, 'lfddp_v_dump_rx.py')
elif os.environ.get('LFV') == 'dumprp':   # 2026-11-27 staged edit of dumprx: --ip-reproject (shooting re-projection instead of IP restoration)
  LF = os.path.join(MECH, 'lfddp_v_dump_rp.py')
elif os.environ.get('LFV') == 'dumprs':   # 2026-11-27 diag item 5: dumprp + --resid-ex (residual exploration from a dead-end incumbent)
  LF = os.path.join(MECH, 'lfddp_v_dump_rs.py')
elif os.environ.get('LFV') == 'dumpold':   # the instrumented copy BEFORE the patience flags (U-A1 regression reference)
  LF = os.path.join(MECH, '..', 'results', 'lfddp_v_dump_pre_patience.py.bak')
elif os.environ.get('LFV') == 'dumpfric':   # 2026-12-01 (liftstack): dumprp with forces sliced as w[:, nu:nu+ncf] (FRIC_RHO, fric_patch.py)
  LF = os.path.join(MECH, '..', '..', 'handoff_2026-11-30_liftstack', 'scripts', 'lfddp_v_dump_fric.py')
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
if any(os.environ.get(k) for k in ('REG_Q', 'REG_V', 'REG_U', 'REG_F', 'REG_ANG', 'REG_ANGS')):   # scaled inertia correction of the lifted IP (2026-11-26, section 15)
  os.environ['IPPAS_EXPORT'] = ''
  sys.path.insert(0, MECH)
  import reg_patch
  reg_patch.apply()
if float(os.environ.get('ICE_MU', '0') or 0) > 0:   # environment-recessive exploration model (2026-11-26, section 15)
  os.environ['IPPAS_EXPORT'] = ''
  sys.path.insert(0, MECH)
  import ice_patch
  ice_patch.apply()
if int(os.environ.get('LIFT_SUB', '0') or 0) > 1:   # 2026-11-30 (pace): sub-stepped lifted planning model (sub_patch.py)
  os.environ['IPPAS_EXPORT'] = ''
  sys.path.insert(0, os.path.join(HERE, '..', '..', 'handoff_2026-11-29_pace', 'scripts'))
  import sub_patch
  sub_patch.apply()
import bench_tasks  # noqa: registers the tasks
sys.path.insert(0, MECH)
import mech_tasks  # noqa: 2026-11-25 mechanism variants
sys.path.insert(0, os.path.join(MECH, '..', '..', 'handoff_2026-11-27_diag', 'scripts'))
import diag_tasks  # noqa: 2026-11-27 diag variants (held goal 'H', grasped starts)
sys.path.insert(0, os.path.join(MECH, '..', '..', 'handoff_2026-11-28_fixes', 'scripts'))
import fix_tasks  # noqa: 2026-11-28 fixes session variants
sys.path.insert(0, os.path.join(MECH, '..', '..', 'handoff_2026-11-28_r3', 'scripts'))
import r3_tasks  # noqa: 2026-11-28 round-3 variants (sticky planning models)
sys.path.insert(0, os.path.join(MECH, '..', '..', 'handoff_2026-11-29_local', 'scripts'))
import loc_tasks  # noqa: 2026-11-29 local session variants (anisotropic planning objects)
sys.path.insert(0, os.path.join(MECH, '..', '..', 'handoff_2026-11-29_pace', 'scripts'))
import pace_tasks  # noqa: 2026-11-29 PACE session problem-setup variants (fixed B, platform, shelf goal, friction, mass)
sys.path.insert(0, os.path.join(MECH, '..', '..', 'handoff_2026-11-29_tools', 'scripts'))
import tool_tasks  # noqa: 2026-11-29 Allegro tool-task held / heavy / lift variants (bar-recipe transfer)
if float(os.environ.get('FCAP', '0') or 0) > 0:   # 2026-11-28: force-capped robot-object contacts in (staged) planning models
  os.environ['IPPAS_EXPORT'] = ''
  import fcap_patch
  fcap_patch.apply()
if getattr(bench_tasks.TASKS.get(sys.argv[1]), 'HOLD_K', 0):   # held goal: clock-gated hold cost (inert without a clock)
  os.environ['IPPAS_EXPORT'] = ''
  import hold_patch
  hold_patch.apply()
if float(os.environ.get('SLACK_W', '0') or 0) > 0:   # 2026-11-28 r3: servo-slack deadband in the planning stage cost (handoff_2026-11-28_r3)
  os.environ['IPPAS_EXPORT'] = ''
  sys.path.insert(0, os.path.join(MECH, '..', '..', 'handoff_2026-11-28_r3', 'scripts'))
  import slack_patch
  slack_patch.apply()
if os.environ.get('FEFF', '0') not in ('', '0'):   # 2026-11-29 local: servo-force effort instead of posture effort
  os.environ['IPPAS_EXPORT'] = ''
  import feff_patch
  feff_patch.apply()
if os.environ.get('IP_OPTS'):   # 2026-11-27 (HANDOFF_collapse_and_restoration.md): IpPasOptions overrides of the PLANNING IPs only, e.g.
  # IP_OPTS=theta_max_fact=1.0 (filter envelope: reject trial points whose L1 constraint violation exceeds 1.0 * max(1, theta_0))
  os.environ['IPPAS_EXPORT'] = ''
  sys.path.insert(0, os.path.dirname(os.path.abspath(LF)))
  sys.path.insert(0, os.path.join(HERE, '..', '..', 'handoff_2026-11-22', 'scripts'))
  import reloc_lms
  for kv_ in os.environ['IP_OPTS'].split(','):
    k_, v_ = kv_.split('=')
    reloc_lms.LMS_KW[k_] = int(v_) if v_.lstrip('-').isdigit() else float(v_)
  print('IP_OPTS:', {k_: reloc_lms.LMS_KW[k_] for k_ in (kv_.split('=')[0] for kv_ in os.environ['IP_OPTS'].split(','))}, flush=True)
if os.environ.get('FFM'):   # planning-model far-field margin override (process-local; the true-law judge does not use LMS_KW)
  sys.path.insert(0, os.path.dirname(os.path.abspath(LF)))
  sys.path.insert(0, os.path.join(HERE, '..', '..', 'handoff_2026-11-22', 'scripts'))   # reloc_lms (2026-11-26 fix for LFV=dump)
  import reloc_lms
  reloc_lms.LMS_KW['far_field_margin'] = float(os.environ['FFM'])
  print('far_field_margin override:', reloc_lms.LMS_KW['far_field_margin'], flush=True)
if os.environ.get('TGATE') or os.environ.get('TRUE_STEP') or float(os.environ.get('FRIC_RHO', '0') or 0) > 0:   # 2026-12-01 (handoff_2026-11-30_liftstack, NOTES.md): opt-in law validity fixes
  # TGATE=<m_t mm>: no friction direction across a gap (pyramidal edges -> normal rows beyond m_t; true AND planning law)
  # TRUE_STEP=sap: the true step integrates SAP's own velocity instead of re-applying efc_force (no judge-only readout jumps)
  os.environ['IPPAS_EXPORT'] = ''
  sys.path.insert(0, os.path.join(MECH, '..', '..', 'handoff_2026-11-30_liftstack', 'scripts'))
  if os.environ.get('TGATE'):
    import tgate_patch
    tgate_patch.enable(float(os.environ['TGATE']) * 1e-3)
    print('TGATE: friction gated beyond', os.environ['TGATE'], 'mm', flush=True)
  if os.environ.get('TRUE_STEP') == 'sap':
    import truestep_patch
    truestep_patch.enable()
    print('TRUE_STEP: SAP-velocity true step', flush=True)
  if float(os.environ.get('FRIC_RHO', '0') or 0) > 0:   # FRIC: bounded friction redistribution in the lifted-IP explorations
    assert os.environ.get('LFV') == 'dumpfric', 'FRIC_RHO needs LFV=dumpfric (driver slices w[:, nu:nu+ncf])'
    sys.path.insert(0, os.path.join(MECH, '..', '..', 'handoff_2026-11-22', 'scripts'))   # ippas_resume / hs_export (start padding)
    import fric_patch
    fric_patch.enable()
    print('FRIC: rho', fric_patch.RHO, 'scope', fric_patch.SCOPE, flush=True)
if os.environ.get('EXPORT_PATCHED') == '1':   # 2026-11-30 (handoff_2026-11-30_speed): export cache ON for patched runs, key salted
  # with the patch/task module sources, flags and env (opt-in; unset = unchanged behaviour)
  sys.path.insert(0, os.path.join(MECH, '..', '..', 'handoff_2026-11-30_speed', 'scripts'))
  import export_salt
  export_salt.apply(LF, _EXPORT0)
runpy.run_path(os.path.abspath(LF), run_name='__main__')
