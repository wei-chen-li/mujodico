import os, sys; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import plan, xfer_tool  # noqa
from scene import Scene, load_task
for t in sys.argv[1:]:
    S = Scene(load_task(t, 0)); m = S.m; o = S.objects[0]
    print(t, 'tool geoms', [(m.geom(g).name, float(m.geom_friction[g][0])) for g in o['geoms']], 'slots', [float(m.geom_friction[g][0]) for g in o['slots']], flush=True)
