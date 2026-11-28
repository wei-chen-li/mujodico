import os, sys
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, '..', '..', 'handoff_2026-11-22', 'scripts')); sys.path.insert(0, os.path.join(HERE, '..', '..', 'handoff_2026-11-23_bench', 'scripts'))
import bench_tasks as T
from reloc_lms import LMS_KW
from mujodico.examples.methods import IppasLiftedMultipleShooting
for name in ('GripperCubeLift', 'GripperPegInsert'):
  t = T.TASKS[name](0)
  a = IppasLiftedMultipleShooting(t, **LMS_KW).transcription; b = IppasLiftedMultipleShooting(t).transcription
  print(name, 'task', t.contact_smoothing, 'LMS_KW trans', a.contact_smoothing, 'default trans', b.contact_smoothing, {k: v for k, v in LMS_KW.items() if 'smooth' in k or 'scale' in k})
