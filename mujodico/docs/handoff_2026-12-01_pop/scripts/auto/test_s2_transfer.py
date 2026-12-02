"""S2 test: auto_e2e.transfer (serial, per plan) vs batch_xfer.transfer_batch (IK in a fork pool; rollouts serial or
batched) on the plans recorded by s2_record.py (results/s2/rec_<Task>_<seed>.pkl).
  python test_s2_transfer.py Task seed [workers] [max_plans]"""
import os, sys, time, json, pickle
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import plan as PL, lp as L, abstract as AB, auto_e2e as E
import xfer_tool  # noqa
import batch_xfer as BX
from scene import Scene, load_task
from kin import Kin
nm, seed = sys.argv[1], int(sys.argv[2]); W = int(sys.argv[3]) if len(sys.argv) > 3 else 8; MP = int(sys.argv[4]) if len(sys.argv) > 4 else 99
REC = pickle.load(open(f'mujodico/docs/handoff_2026-12-01_pop/results/s2/rec_{nm}_{seed}.pkl', 'rb'))['transfer'][:MP]
S = Scene(load_task(nm, seed)); S.seed = seed; K_ = Kin(S, 2000); B = L.build(S, K_, Kreg=12); AM = AB.AbstractModel(S, K_); IKs = PL.IK(S, K_)
pool = BX.SeedPool(S, AM, IKs, W)          # fork before any JAX work
import tgate_patch, truestep_patch; tgate_patch.enable(0.5e-3, 'true'); truestep_patch.enable()
from simtools import sim_true, metric
import bench_tasks as T
# warm-up (compile both the dt and the dt/2 judges; a per-seed fixed cost in either path)
t = time.time(); sim_true(S.task, np.zeros((S.task.horizon, S.m.nu)))
fname = nm + 'F2T'
if fname not in T.TASKS:
    if hasattr(T.TASKS[nm], 'DT'): xfer_tool.fine_alg(nm, 2)
    else:
        import pace_tasks; pace_tasks.fine_tc(nm, 2)
sim_true(T.TASKS[fname](seed), np.zeros((2 * S.task.horizon, S.m.nu))); t_warm = time.time() - t
plans = [(r['on'], r['sol']) for r in REC]
# light judge: cold build + first call, then bitwise vs sim_true on the recorded controls (dt and dt/2)
t = time.time(); BX.sim_true_light(S.task, REC[0]['us']); BX.sim_true_light(T.TASKS[fname](seed), np.repeat(REC[0]['us'], 2, 0)); t_light_cold = time.time() - t
dl = max(float(np.nanmax(np.abs(BX.sim_true_light(S.task, r['us']) - sim_true(S.task, r['us'])))) for r in REC)
dl2 = max(float(np.nanmax(np.abs(BX.sim_true_light(T.TASKS[fname](seed), np.repeat(r['us'], 2, 0)) - sim_true(T.TASKS[fname](seed), np.repeat(r['us'], 2, 0))))) for r in REC)
t = time.time(); [sim_true(S.task, r['us']) for r in REC]; t_st = (time.time() - t) / len(REC)
t = time.time(); [BX.sim_true_light(S.task, r['us']) for r in REC]; t_sl = (time.time() - t) / len(REC)
t = time.time(); XB = BX.rollout_batch(S.task, np.stack([r['us'] for r in REC])); t_rb = time.time() - t
t = time.time(); XB = BX.rollout_batch(S.task, np.stack([r['us'] for r in REC])); t_rb2 = time.time() - t
drb = max(float(np.nanmax(np.abs(XB[i][-1] - sim_true(S.task, r['us'])[-1]))) for i, r in enumerate(REC))
print('LIGHT', json.dumps(dict(t_light_cold=round(t_light_cold, 1), maxdiff_light_dt=dl, maxdiff_light_dt2=dl2, per_rollout_sim_true=round(t_st, 3), per_rollout_light=round(t_sl, 3),
      rollout_batch_compile=round(t_rb, 1), rollout_batch_run=round(t_rb2, 2), maxdiff_batch_final=drb)), flush=True)
# IK: plan.IK vs FastIK on the first plan (bitwise)
on0, sol0 = plans[0]
t = time.time(); r1 = BX._ik_run(S, AM, IKs, on0, sol0, np.zeros(3)); t_ik = time.time() - t
t = time.time(); r2 = BX._ik_run(S, AM, BX.FastIK(IKs), on0, sol0, np.zeros(3)); t_fik = time.time() - t
print('FASTIK', json.dumps(dict(t_ik=round(t_ik, 1), t_fastik=round(t_fik, 1), maxdiff_X=float(np.abs(r1[0] - r2[0]).max()), errs_equal=r1[3] == r2[3])), flush=True); print('plans', len(plans), 'warm-up (compile)', round(t_warm, 1), flush=True)
t = time.time(); ser = [E.transfer(S, AM, IKs, B, on, sol, sim_true, metric) for on, sol in plans]; t_ser = time.time() - t
t = time.time(); bat = BX.transfer_batch(pool, S, AM, IKs, B, plans, BX.sim_true_light, metric); t_bat = time.time() - t
t = time.time(); bat2 = BX.transfer_batch(pool, S, AM, IKs, B, plans, BX.sim_true_light, metric, batched_rollouts=True); t_bat2 = time.time() - t
def cmp(X):
    du = max(float(np.abs(a[0] - b[0]).max()) for a, b in zip(ser, X))
    df = max(abs(a[1]['final'] - b[1]['final']) if np.isfinite(a[1]['final']) else (0.0 if not np.isfinite(b[1]['final']) else 1e9) for a, b in zip(ser, X))
    same = all(json.dumps(a[1], sort_keys=True, default=float) == json.dumps(b[1], sort_keys=True, default=float) for a, b in zip(ser, X))
    return du, df, same
r = dict(task=nm, seed=seed, plans=len(plans), workers=W, t_warm=round(t_warm, 1), t_serial=round(t_ser, 1), t_batch=round(t_bat, 1), t_batch_rollouts=round(t_bat2, 1),
         speedup=round(t_ser / t_bat, 2), speedup_batched_rollouts=round(t_ser / t_bat2, 2),
         serial_vs_recorded_final=[(round(a[1]['final'], 6), round(rr['out']['final'], 6)) for a, rr in zip(ser, REC)],
         batch_max_dus_dfinal_outs_identical=cmp(bat), batchroll_max_dus_dfinal_outs_identical=cmp(bat2),
         finals_batchroll=[round(b[1]['final'], 6) for b in bat2], fpos=[a[1]['fpos'] for a in ser])
print('S2XFER', json.dumps(r, default=float), flush=True); pool.close()
