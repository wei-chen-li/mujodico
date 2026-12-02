"""S2 integration reference: auto_e2e.main() (no --shard) with batch_xfer: one fork pool per seed (static checks with
look-ahead + transfer IK), FastIK, the light judge, and all transfers of the seed deferred to one transfer_batch call
(the candidate loop's break rule depends on the NLP only, so the rows / best plan are the same as the serial path).
Outputs: results/s2/bench_s2.jsonl and results/s2/<label>_<task>_<seed>.npz.
  python s2_e2e.py <Task:seed> [--label L] [--cand 32] [--try 6] [--top 2] [--workers 8]"""
import os, sys, json, time, argparse
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import plan as PL, lp as L, abstract as AB, auto_e2e as E
import xfer_tool  # noqa
import batch_xfer as BX
from scene import Scene, load_task
from kin import Kin
OUT = 'mujodico/docs/handoff_2026-12-01_pop/results/s2'


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('task'); ap.add_argument('--label', default='S2E'); ap.add_argument('--cand', type=int, default=32)
    ap.add_argument('--try', dest='ntry', type=int, default=6); ap.add_argument('--top', type=int, default=2); ap.add_argument('--K', type=int, default=12)
    ap.add_argument('--workers', type=int, default=8)
    a = ap.parse_args(); TM = {}
    nm, _, sd = a.task.partition(':'); seed = int(sd or 0); t0 = time.time()
    S = Scene(load_task(nm, seed)); S.seed = seed; K_ = Kin(S, 2000); B = L.build(S, K_, Kreg=a.K); AM = AB.AbstractModel(S, K_); IKs = PL.IK(S, K_)
    pool = BX.SeedPool(S, AM, IKs, a.workers)            # (1) fork before any JAX computation
    import tgate_patch, truestep_patch; tgate_patch.enable(0.5e-3, 'true'); truestep_patch.enable()
    from simtools import metric
    sim = BX.sim_true_light                                # (2) same judge, no IP-PAS solver build
    m = S.m; T = S.task.horizon * m.opt.timestep
    import objpath; way, way_info = objpath.plan(S, AM)
    cache = os.path.join(PL.RES_DIR, f'lp_{nm}_{seed}_K{a.K}.npz'); t1 = time.time()
    if os.path.exists(cache): prior = np.load(cache)['a']
    else:
        r = None
        try:
            import lp_ipm; r = lp_ipm.solve_decomposed_ipm(B); r = r if r.get('status') == 'ok' else None
        except Exception as e: print('LP: IPM failed, HiGHS fallback:', repr(e)[:100], flush=True)
        if r is None: r = L.solve_decomposed(B)
        prior = r['a']; np.savez(cache, a=prior, slack=r['slack'])
    t_lp = time.time() - t1; joint = L.joint_at_stage(B)
    C = PL.sample_grasps(B, prior, np.random.default_rng(seed), a.cand, joint=joint)
    scored = sorted(((PL.mode_fixed(PL.for_sequence(B, c), c), c) for c in C),
                    key=lambda z: z[0][1] + PL.LATE_W * PL.for_sequence(B, z[1])['k_lift'] + PL.SPREAD_W * PL.closing_spread(B, z[1]))
    cands = [c for _, c in scored]
    rows = []; Pn = len(B['R']); ntried = 0; n_static_rej = 0; pending = []; t_static = 0.0; t_nlp = 0.0
    gen = BX.candidate_static(pool, B, cands)            # (3) static checks: pool, look-ahead, serial decisions
    while True:
        if ntried >= a.ntry or sum(1 for r_ in rows if r_.get('nlp_ok') and not r_.get('round')) >= a.top: break
        ts = time.time(); nxt = next(gen, None); t_static += time.time() - ts
        if nxt is None: break
        idx, ok_g, g0, rej = nxt; c = cands[idx]
        if rej: n_static_rej += 1; continue
        gp, gr, gc = g0; on = c < Pn
        pts = np.array([B['R'][c[-1, i]]['c_body'] if c[-1, i] < Pn else np.zeros(3) for i in range(c.shape[1])])
        nrm = np.array([B['R'][c[-1, i]]['n'] if c[-1, i] < Pn else np.zeros(3) for i in range(c.shape[1])])
        rank = ntried; ntried += 1
        npath = E.nominal_path(S, AM, B, c, way)
        for env in E.env_schedules(S, AM, B, c, npath):
            t2 = time.time(); sol = AM.solve(on, T, pts=pts, nrm=nrm, env=env, grasp0=(gp, gr, gc), max_iter=E.NLP_ITERS, objp0=[p_ for p_, _ in npath])
            vmax = max(sol.get('viol_by_group', {0: 0}).values()); nlp_ok = sol['status'] == 'Solve_Succeeded' or vmax < E.ACCEPT_VIOL
            sols = [(sol, vmax, nlp_ok, env, 0)]; cur = npath
            for rnd in range(1, E.INTERLEAVE + 1):
                ps, _, _, pe, _ = sols[-1]
                dev = max(float(np.linalg.norm(ps['obj_p'][k] - cur[k][0])) for k in range(len(cur)))
                if dev < E.INTERLEAVE_TOL: break
                cur = [(ps['obj_p'][k], ps['obj_R'][k]) for k in range(len(cur))]
                env2 = next((e_ for e_ in E.env_schedules(S, AM, B, c, cur) if e_['jitter'] == pe['jitter']), pe)
                try: sol2 = AM.solve(on, T, pts=pts, nrm=nrm, env=env2, grasp0=(gp, gr, gc), max_iter=E.NLP_ITERS, objp0=[p_ for p_, _ in cur])
                except RuntimeError as e_: print('INTERLEAVE round', rnd, 'schedule infeasible to build:', repr(e_)[:80], flush=True); break
                v2 = max(sol2.get('viol_by_group', {0: 0}).values()); sols.append((sol2, v2, sol2['status'] == 'Solve_Succeeded' or v2 < E.ACCEPT_VIOL, env2, rnd))
            t_nlp += time.time() - t2
            for sol, vmax, nlp_ok, env, rnd in sols:
                row = dict(label=a.label, task=nm, seed=seed, grasp=[int(v) for v in c[-1]], jitter=env['jitter'], round=rnd, nlp=sol['status'], nlp_iters=sol['iters'],
                           nlp_viol=vmax, nlp_ok=bool(nlp_ok), plan_goal_err=float(np.linalg.norm(sol['obj_p'][-1] - S.objects[0]['goal'][:3])), cand_rank=rank)
                if nlp_ok: pending.append((len(rows), on, sol))     # (4) transfer deferred
                rows.append(row)
    tx = time.time(); best = None
    outs = BX.transfer_batch(pool, S, AM, IKs, B, [(on, sol) for _, on, sol in pending], sim, metric) if pending else []
    t_xfer = time.time() - tx
    for (ri, _, _), (us, res) in zip(pending, outs):    # same order as the serial loop -> same best
        row = rows[ri]; row.update(res); row['key'] = (max(res['final'], res.get('final_fine', res['final'])) if res['ok'] else 10 + res['final'])
        if best is None or row['key'] < best[0]['key']: best = (row, us)
    for r_ in rows: print('ROW', json.dumps(r_, default=float), flush=True)
    pool.close()
    summ = dict(label=a.label, task=nm, seed=seed, summary=True, lp_s=round(t_lp, 1), wall=round(time.time() - t0, 1), t_static=round(t_static, 1), t_nlp=round(t_nlp, 1),
                t_transfer=round(t_xfer, 1), n_plans=len(pending), n_tried=ntried, n_static_rejected=n_static_rej, n_nlp_ok=sum(1 for r_ in rows if r_.get('nlp_ok')),
                final=best[0]['final'] if best else None, ok=bool(best and best[0]['ok']), robust=bool(best and best[0]['ok'] and best[0].get('final_fine', 9) < 0.01))
    os.makedirs(OUT, exist_ok=True)
    if best is not None: np.savez(os.path.join(OUT, f'{a.label}_{nm}_{seed}.npz'), us=best[1])
    with open(os.path.join(OUT, 'bench_s2.jsonl'), 'a') as fh:
        for r_ in rows + [summ]: fh.write(json.dumps(r_, default=float) + '\n')
    print('SUMMARY', json.dumps(summ, default=float), flush=True)


if __name__ == '__main__': main()
