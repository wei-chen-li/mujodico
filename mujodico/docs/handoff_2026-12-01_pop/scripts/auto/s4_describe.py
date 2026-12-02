"""S4: print the multi-body abstract model's bodies and contact candidates. usage: s4_describe.py Task[:seed] ..."""
import os, sys; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import plan  # noqa (paths)
import xfer_tool  # noqa
from scene import Scene, load_task
from kin import Kin
import abstract_multi as AMU
for a in sys.argv[1:]:
    nm, _, sd = a.partition(':'); S = Scene(load_task(nm, int(sd or 0))); K_ = Kin(S, 500)
    MM = AMU.MultiModel(S, K_, nsamp=500); print('=====', nm); print(MM.describe(), flush=True)
