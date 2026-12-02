"""S4: rest metric (do-nothing) per task / seed under the honest judge's metric."""
import os, sys; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import plan, xfer_tool  # noqa
from scene import load_task
from simtools import metric
for a in sys.argv[1:]:
    t, _, s = a.partition(':'); task = load_task(t, int(s)); print('REST', t, s, round(float(metric(task, np.asarray(task.x_0))), 4), flush=True)
