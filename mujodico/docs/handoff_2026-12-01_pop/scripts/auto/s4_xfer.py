"""S4: re-run the transfer of a pickled multi-body plan (SOL_*.pkl from auto_e2e_multi.py with S4_DUMP) and trace it.
usage: s4_xfer.py Task:seed SOL.pkl [ups]"""
import os, sys, copy, pickle, json; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import plan as PL, lp as L, auto_e2e as E2E, auto_e2e_multi as AEM, abstract_multi as AMU
import xfer_tool  # noqa
import tgate_patch, truestep_patch; tgate_patch.enable(0.5e-3, 'true'); truestep_patch.enable()
from simtools import sim_true, metric
from scene import Scene, load_task
from kin import Kin
nm, _, sd = sys.argv[1].partition(':'); seed = int(sd or 0); S = Scene(load_task(nm, seed)); S.seed = seed
K_ = Kin(S, 2000); B = L.build(S, K_); MM = AMU.MultiModel(S, K_); IKs = PL.IK(S, K_)
z = pickle.load(open(sys.argv[2], 'rb')); sol, on = z['sol'], z['on']; ups = int(sys.argv[3]) if len(sys.argv) > 3 else AEM.UPS
Sp = copy.copy(S); Sp.objects = [dict(o) for o in S.objects]; g7 = np.array(Sp.objects[0]['goal'], float); g7[:3] = sol['obj_p'][-1]; Sp.objects[0]['goal'] = g7
if os.environ.get('S4_WCT') == '1':   # with the work-point correction (bb schedule rebuilt from the plan's body-body forces)
    bb = np.zeros((on.shape[0], len(MM.bbc)), int)
    for (k, c) in sol['f_bb']: bb[k, c] = 2
    AEM.UPS = ups; us, res = AEM.transfer_wc(S, MM, IKs, B, on, sol, bb, sim_true, metric)
else:
    sf, onf, Bf = AEM.refine(sol, on, B, ups, MM)
    us, res = E2E.transfer(Sp, MM, IKs, Bf, onf, sf, sim_true, metric)
print('RES', json.dumps(res), flush=True)
out = os.environ.get('S4_US_OUT')
if out: np.savez(out, us=us)
