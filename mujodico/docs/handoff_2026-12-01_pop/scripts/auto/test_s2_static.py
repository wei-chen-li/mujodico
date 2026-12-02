"""S2 test: static grasp checks, serial AbstractModel.static_grasp vs batch_xfer (cached NLP; pool), on every scored
candidate of a seed (both the primary ncos=0.7 and the fallback ncos=-1 check), plus the auto_e2e decision sequence.
  python test_s2_static.py Task seed [workers]"""
import os, sys, time, json
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import plan as PL, lp as L, abstract as AB
import xfer_tool  # noqa
import batch_xfer as BX
from scene import Scene, load_task
from kin import Kin
nm, seed = sys.argv[1], int(sys.argv[2]); W = int(sys.argv[3]) if len(sys.argv) > 3 else 8
S = Scene(load_task(nm, seed)); S.seed = seed; K_ = Kin(S, 2000); B = L.build(S, K_, Kreg=12); AM = AB.AbstractModel(S, K_)
pool = BX.StaticPool(AM, W)   # fork before anything else
prior = np.load(os.path.join(PL.RES_DIR, f'lp_{nm}_{seed}_K12.npz'))['a']; joint = L.joint_at_stage(B)
C = PL.sample_grasps(B, prior, np.random.default_rng(seed), 32, joint=joint)
t = time.time()
scored = sorted(((PL.mode_fixed(PL.for_sequence(B, c), c), c) for c in C),
                key=lambda z: z[0][1] + PL.LATE_W * PL.for_sequence(B, z[1])['k_lift'] + PL.SPREAD_W * PL.closing_spread(B, z[1]))
cands = [c for _, c in scored]; print('candidates', len(cands), 'scoring', round(time.time() - t, 1), 's', flush=True)
jobs = [BX.grasp_inputs(B, c) + (nc,) for c in cands for nc in (0.7, -1.0)]
# 1) serial, exactly as auto_e2e
t = time.time(); ser = [AM.static_grasp(a, n, ncos=nc) for a, n, nc in jobs]; t_ser = time.time() - t
# 2) cached NLP, one process
chk = BX.StaticChecker(AM); t = time.time(); cac = [chk.check(a, n, ncos=nc) for a, n, nc in jobs]; t_cac = time.time() - t
chkx = BX.StaticChecker(AM, expand=True); t = time.time(); exx = [chkx.check(a, n, ncos=nc) for a, n, nc in jobs]; t_exp = time.time() - t
it_ = []
# 3) pool (all prefetched)
t = time.time(); pool.prefetch(jobs); poo = [pool.get(a, n, nc) for a, n, nc in jobs]; t_pool = time.time() - t
def cmp(X, Y):
    dec = sum(x[0] != y[0] for x, y in zip(X, Y)); dv = max(max(np.abs(x[i] - y[i]).max() for i in (1, 2, 3)) for x, y in zip(X, Y)); return dec, float(dv)
d_c, v_c = cmp(ser, cac); d_x, v_x = cmp(ser, exx); d_p, v_p = cmp(ser, poo)
# 4) decision sequence (auto_e2e loop: primary, fallback, seen_free) serial vs candidate_static generator
seen = set(); dec_ser = []
for k in range(len(cands)):
    ok, gp, gr, gc = ser[2 * k]
    if not ok:
        ok, gp, gr, gc = ser[2 * k + 1]
        if not ok or tuple(jobs[2 * k][0]) in seen: dec_ser.append(False); continue
        seen.add(tuple(jobs[2 * k][0]))
    dec_ser.append(True)
gen = [ok for _, ok, _, _ in BX.candidate_static(pool, B, cands)]
r = dict(task=nm, seed=seed, n_cand=len(cands), n_checks=len(jobs), n_ok_primary=sum(x[0] for x in ser[0::2]), n_ok_fallback=sum(x[0] for x in ser[1::2]),
         decisions_accept=sum(dec_ser), decision_mismatch_cached=d_c, maxdiff_cached=v_c, decision_mismatch_pool=d_p, maxdiff_pool=v_p,
         sequence_identical=gen == dec_ser, decision_mismatch_expand=d_x, maxdiff_expand=v_x, t_expand=round(t_exp, 2), t_serial=round(t_ser, 2), t_cached=round(t_cac, 2), t_pool=round(t_pool, 2), workers=W,
         speedup_cached=round(t_ser / t_cac, 1), speedup_pool=round(t_ser / t_pool, 1))
print('S2STATIC', json.dumps(r), flush=True); pool.close()
