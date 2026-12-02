"""EXPORT_PATCHED=1 (2026-11-30 speed handoff): keep the on-disk IP-PAS export cache ON for patched runs.

plfv_dump.py turns the export cache off (IPPAS_EXPORT='') whenever a runtime patch is applied, because the export key
(IppasLiftedMultipleShooting._fingerprint: package source, planning model, task arrays, settings) does not see the
patches.  Every patched run therefore re-traces every solver in every process.

apply() is called by plfv_dump.py after all patches are applied and before the driver runs.  It restores IPPAS_EXPORT
and folds a SALT into the fingerprint that covers what the patches can change:
  * the source of every loaded module that lives under mujodico/docs (patch modules, task modules, reloc_lms, ...)
    and the driver file itself,
  * the task name and the command-line flags (minus pure data paths: --from-us, --init-plan),
  * the whole environment minus a denylist of host/job variables (over-inclusive on purpose: an unneeded variable only
    costs a cache miss; a missing one could serve a stale program).
Not covered: data files a patch reads from disk other than Python source (none known on 2026-11-30).
"""
import os, sys, hashlib

_DENY_PREFIX = ('SLURM_', 'SBATCH_', 'SRUN_', 'PMI_', 'PMIX_', 'OMPI_', 'LMOD', '__LMOD', '_LMOD', 'MODULE', 'BASH_FUNC',
                'SSH_', 'XDG_', 'VSCODE', 'TERM', 'LC_', 'CLAUDE', 'GIT_', 'CONDA', 'KRB5', 'DBUS', 'CUDA_VISIBLE',
                'GPU_DEVICE', 'ROCR_', 'NVIDIA_', 'ZE_', 'ENVIRONMENT')
_DENY = {'PATH', 'LD_LIBRARY_PATH', 'MANPATH', 'PWD', 'OLDPWD', 'HOME', 'USER', 'LOGNAME', 'HOSTNAME', 'HOST', 'SHLVL',
         'SHELL', 'MAIL', 'LANG', 'DISPLAY', '_', 'PS1', 'HISTCONTROL', 'HISTSIZE', 'TMPDIR', 'TMP', 'LESSOPEN', 'LS_COLORS',
         'which_declare', 'CPATH', 'LIBRARY_PATH', 'PKG_CONFIG_PATH', 'PYTHONPATH', 'NOHUP', 'COLORTERM', 'EDITOR',
         # driver / dispatcher data paths and bookkeeping (never traced)
         'RESDIR', 'DUMP', 'DUMP_KINDS', 'DUMP_MAX_DDP', 'SAVE_DIR', 'SEEDS', 'IPPAS_EXPORT', 'IPPAS_JAX_CACHE', 'EXPORT_PATCHED',
         'GRB_LICENSE_FILE', 'GRB_THREADS', 'GRB_TL', 'MUJOCO_GL', 'XLA_PYTHON_CLIENT_MEM_FRACTION',
         'XLA_PYTHON_CLIENT_PREALLOCATE', 'OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'STOP_FIRST', 'STOP_FIRST_MULTI'}
_DATA_FLAGS = ('--from-us', '--init-plan')


def _docs_root():
  return os.path.realpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..'))


def salt(lf):
  docs = _docs_root(); h = hashlib.sha256(); mods = []
  files = {os.path.realpath(lf)}
  for m in list(sys.modules.values()):
    f = getattr(m, '__file__', None)
    if f and f.endswith('.py') and os.path.realpath(f).startswith(docs + os.sep):
      files.add(os.path.realpath(f))
  for f in sorted(files):
    h.update(f[len(docs):].encode()); h.update(open(f, 'rb').read()); mods.append(os.path.basename(f))
  av = sys.argv[1:2] + sys.argv[5:]; keep = []; i = 0
  while i < len(av):
    if av[i] in _DATA_FLAGS: i += 2; continue
    keep.append(av[i]); i += 1
  h.update(repr(keep).encode())
  env = sorted((k, v) for k, v in os.environ.items()
               if k not in _DENY and not k.startswith(_DENY_PREFIX))
  h.update(repr(env).encode())
  return h.hexdigest(), mods, keep, [k for k, _ in env]


def apply(lf, export0):
  if export0 is None:
    os.environ.pop('IPPAS_EXPORT', None)    # the package default (<IPPAS_JAX_CACHE>/export)
  else:
    os.environ['IPPAS_EXPORT'] = export0
  if os.environ.get('EXPORT_DIR'):
    os.environ['IPPAS_EXPORT'] = os.environ['EXPORT_DIR']
  s, mods, keep, envk = salt(lf)
  from mujodico.examples.methods import ippas_lifted_multiple_shooting as _ilms
  cls = _ilms.IppasLiftedMultipleShooting
  if not getattr(cls, '_salted', False):
    _fp0 = cls._fingerprint
    def _fingerprint(self, cfg, _fp0=_fp0):
      return hashlib.sha256((_fp0(self, cfg) + '|patch-salt|' + s).encode()).hexdigest()
    cls._fingerprint = _fingerprint; cls._salted = True
  print(f'EXPORT_PATCHED: export cache ON ({os.environ.get("IPPAS_EXPORT") or "default dir"}), salt {s[:12]} over '
        f'{len(mods)} docs modules, flags {keep}, {len(envk)} env vars', flush=True)
  if os.environ.get('EXPORT_SALT_VERBOSE') == '1':
    print('EXPORT_PATCHED modules:', mods, '\nEXPORT_PATCHED env:', envk, flush=True)
  return s
