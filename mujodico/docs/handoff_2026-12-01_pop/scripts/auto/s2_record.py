"""S2: run auto_e2e.main() unchanged under cProfile, with stage timers, and record every transfer() input (on, sol) and
every static_grasp call (args + result) for offline serial-vs-batched replays. Outputs go to results/s2 (not bench.jsonl).
  python s2_record.py <Task:seed> [auto_e2e args...]"""
import os, sys, time, pickle, cProfile, pstats, shutil, glob
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import plan as PL, abstract as AB, auto_e2e as E
SRC = PL.RES_DIR; OUT = 'mujodico/docs/handoff_2026-12-01_pop/results/s2'; os.makedirs(OUT, exist_ok=True)
for f in glob.glob(os.path.join(SRC, 'lp_*.npz')):
    if not os.path.exists(os.path.join(OUT, os.path.basename(f))): shutil.copy(f, OUT)
PL.RES_DIR = OUT
task = sys.argv[1]; nm, _, sd = task.partition(':'); tag = f'{nm}_{sd}'
T = {}; REC = dict(transfer=[], static=[])
def timed(name, fn):
    def w(*a, **k):
        t = time.time()
        try: return fn(*a, **k)
        finally: T[name] = T.get(name, [0.0, 0]); T[name][0] += time.time() - t; T[name][1] += 1
    return w
_sg = AB.AbstractModel.static_grasp
def sg(self, assign, nreg, ncos=0.7, max_iter=200):
    t = time.time(); r = _sg(self, assign, nreg, ncos=ncos, max_iter=max_iter)
    REC['static'].append(dict(assign=np.array(assign), nreg=np.array(nreg), ncos=ncos, max_iter=max_iter, ok=r[0], bp=r[1], br=r[2], cores=r[3], t=time.time() - t)); return r
AB.AbstractModel.static_grasp = timed('static_grasp', sg)
_tr = E.transfer
def tr(S, AM, IKs, B, on, sol, sim_true, metric, fine=2):
    t = time.time(); us, out = _tr(S, AM, IKs, B, on, sol, sim_true, metric, fine)
    REC['transfer'].append(dict(on=on, sol=sol, us=us, out=out, t=time.time() - t))
    with open(os.path.join(OUT, f'rec_{tag}.pkl'), 'wb') as fh: pickle.dump(REC, fh)
    return us, out
E.transfer = timed('transfer', tr)
AB.AbstractModel.solve = timed('abstract_solve', AB.AbstractModel.solve)
PL.IK.solve = timed('ik_solve', PL.IK.solve)
PL.rollout_plan = timed('rollout_plan', PL.rollout_plan)
PL.controls = timed('controls', PL.controls)
import simtools; simtools.sim_true = timed('sim_true', simtools.sim_true)
sys.argv = ['auto_e2e.py'] + sys.argv[1:] + ['--label', 'S2REC']
t0 = time.time(); pr = cProfile.Profile(); pr.enable(); E.main(); pr.disable()
with open(os.path.join(OUT, f'rec_{tag}.pkl'), 'wb') as fh: pickle.dump(REC, fh)
print('S2TIMERS', tag, 'wall', round(time.time() - t0, 1), {k: (round(v[0], 1), v[1]) for k, v in T.items()}, flush=True)
pstats.Stats(pr).sort_stats('cumulative').print_stats(45)
