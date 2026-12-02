"""S9 test driver: auto_e2e.py with the candidate step replaced by lp_round (patch-level LP + deterministic conditional
rounding). Everything downstream is auto_e2e's own functions (nominal_path, env_schedules, interleaving loop, transfer via
batch_xfer); only the candidates, the static check's initial guess / soft target and the abstract model's soft target
(abstract.solve(pt_target=...), S9 hook) differ.

  python auto_e2e_round.py <Task:seed> [--label S9_R] [--cand 8] [--try 4] [--top 2]
Env: ROUND_PTW (soft-target weight per contact knot, 0 = initial guess only), ROUND_STATIC_W (static-check target weight),
     ROUND_TIME_W, ROUND_DIST, ROUND_FIRST (lp_round settings).
"""
import os, sys, json, time, argparse
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import plan as PL, abstract as AB, auto_e2e as E, lp_round as LR
import xfer_tool  # noqa: F401
from scene import Scene, load_task
from kin import Kin

PTW = float(os.environ.get('ROUND_PTW', '0'))     # gate: soft target hurt (S9_round vs S9Z_round) -> off by default
STATIC_W = float(os.environ.get('ROUND_STATIC_W', '0'))
FAMILIES = os.environ.get('ROUND_FAMILIES', '1') == '1'   # also the all-slots-in-contact rounding family


def pt_dev(sol, on, q):
    """per contact slot at the last knot: distance (mm) of the solved core from the LP target (object frame)."""
    out = []
    for i in range(on.shape[1]):
        if not on[-1, i]: continue
        R = sol['obj_R'][-1]; qs = R.T @ (sol['cores'][-1, i] - sol['obj_p'][-1]); out.append(round(1e3 * float(np.linalg.norm(qs - q[i])), 1))
    return out


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('task'); ap.add_argument('--label', default='S9_R'); ap.add_argument('--cand', type=int, default=8)
    ap.add_argument('--try', dest='ntry', type=int, default=4); ap.add_argument('--top', type=int, default=2)
    a = ap.parse_args()
    import tgate_patch, truestep_patch; tgate_patch.enable(0.5e-3, 'true'); truestep_patch.enable()
    from simtools import sim_true, metric
    nm, _, sd = a.task.partition(':'); seed = int(sd or 0); t0 = time.time()
    S = Scene(load_task(nm, seed)); S.seed = seed; K_ = Kin(S, 2000); AM = AB.AbstractModel(S, K_); IKs = PL.IK(S, K_)
    B = LR.build_patch(S, K_)
    pool = None; BATCH = E.BATCH
    if BATCH:
        import batch_xfer as BX; pool = BX.SeedPool(S, AM, IKs, E.WORKERS); sim_true = BX.sim_true_light
    m = S.m; T = S.task.horizon * m.opt.timestep
    import objpath; t_p = time.time(); way, way_info = objpath.plan(S, AM); print('object path:', way_info, f'{time.time() - t_p:.1f} s', flush=True)
    t1 = time.time(); C, rinfo = LR.candidates(B, a.cand)
    if FAMILIES:   # second family: every slot in contact; interleaved with the LP-chosen-free family
        C2, rinfo2 = LR.candidates(B, a.cand, must_all=True); rinfo = dict(min=rinfo, all=rinfo2)
        C = sorted(C + C2, key=LR.rank_key(B))   # both families, same ranking as within a family
    t_lp = time.time() - t1
    print('ROUND', json.dumps(rinfo, default=float), flush=True)
    Pn = len(B['R']); rows = []; best = None; ntried = 0; n_static_rej = 0; seen_free = set(); t_static = 0.0; pending = []
    # exact static check of every rounding (cheap), then candidates in LP order with primary-pass (patch normal) first
    ts = time.time(); chk = []
    for ci, z in enumerate(C):
        on = z['c'] < Pn; q = np.array([z['pts'][i] + AM.rad[g] * z['nrm'][i] for i, g in enumerate(AM.slots)])        # core targets (body frame)
        r1 = LR.static_grasp_target(AM, on[-1], z['nrm'], q, STATIC_W); lvl = 0
        if not r1[0]: r1 = LR.static_grasp_target(AM, on[-1], z['nrm'], q, STATIC_W, ncos=-1.0); lvl = 1
        if not r1[0]: n_static_rej += 1; continue
        chk.append((lvl, ci, z, q, r1))
    chk.sort(key=lambda x: (x[0], x[1])); t_static = time.time() - ts; n_primary = sum(1 for x in chk if x[0] == 0)
    for lvl, ci, z, q, (ok_g, gp, gr, gc) in chk:
        if ntried >= a.ntry or sum(1 for r_ in rows if r_.get('nlp_ok') and not r_.get('round')) >= a.top: break
        c = z['c']; on = c < Pn; pts, nrm = z['pts'], z['nrm']
        if lvl == 1:   # same rule as auto_e2e: a fallback (contacts anywhere) assignment is used once
            if tuple(on[-1]) in seen_free: continue
            seen_free.add(tuple(on[-1]))
        rank = ntried; ntried += 1
        pt = dict(on=on[-1], q=q, w=PTW) if PTW > 0 else None
        npath = E.nominal_path(S, AM, B, c, way)
        for env in E.env_schedules(S, AM, B, c, npath):
            t2 = time.time(); sol = AM.solve(on, T, pts=pts, nrm=nrm, env=env, grasp0=(gp, gr, gc), max_iter=E.NLP_ITERS, objp0=[p_ for p_, _ in npath],
                                             objR0=[R_ for _, R_ in npath] if E.ROT_INIT else None, pt_target=pt)
            vmax = max(sol.get('viol_by_group', {0: 0}).values()); nlp_ok = sol['status'] == 'Solve_Succeeded' or vmax < E.ACCEPT_VIOL
            sols = [(sol, vmax, nlp_ok, env, 0, time.time() - t2)]; cur = npath
            for rnd in range(1, E.INTERLEAVE + 1):
                ps, _, _, pe, _, _ = sols[-1]
                dev = max(float(np.linalg.norm(ps['obj_p'][k] - cur[k][0])) for k in range(len(cur)))
                if dev < E.INTERLEAVE_TOL: break
                cur = [(ps['obj_p'][k], ps['obj_R'][k]) for k in range(len(cur))]
                env2 = next((e_ for e_ in E.env_schedules(S, AM, B, c, cur) if e_['jitter'] == pe['jitter']), pe)
                t3 = time.time()
                try: sol2 = AM.solve(on, T, pts=pts, nrm=nrm, env=env2, grasp0=(gp, gr, gc), max_iter=E.NLP_ITERS, objp0=[p_ for p_, _ in cur],
                                     objR0=[R_ for _, R_ in cur] if E.ROT_INIT else None, pt_target=pt)
                except RuntimeError as e_: print('INTERLEAVE round', rnd, 'schedule infeasible to build:', repr(e_)[:80], flush=True); break
                v2 = max(sol2.get('viol_by_group', {0: 0}).values()); sols.append((sol2, v2, sol2['status'] == 'Solve_Succeeded' or v2 < E.ACCEPT_VIOL, env2, rnd, time.time() - t3))
            for sol, vmax, nlp_ok, env, rnd, dt_ in sols:
                row = dict(label=a.label, task=nm, seed=seed, grasp=[int(v) for v in c[-1]], onset=z['onset'], lp_obj=round(z['obj'], 3), lp_slack=z['slack'], jitter=env['jitter'], round=rnd,
                           viol_groups={k_: v_ for k_, v_ in sol.get('viol_by_group', {}).items() if v_ > 1e-3}, robot_on=[[int(v) for v in r_] for r_ in on.T],
                           env_on=[[int(v) for v in r_] for r_ in env['on'].T], nlp=sol['status'], nlp_iters=sol['iters'], nlp_s=round(dt_, 1), nlp_viol=vmax, nlp_ok=bool(nlp_ok),
                           plan_goal_err=float(np.linalg.norm(sol['obj_p'][-1] - S.objects[0]['goal'][:3])), pt_dev_mm=pt_dev(sol, on, q), cand_rank=rank, lp_rank=ci, margin=round(z['margin'], 4), static_lvl=lvl, family='all' if all(on[-1]) else 'min')
                if nlp_ok and BATCH: pending.append((len(rows), on, sol))
                elif nlp_ok:
                    us, res = E.transfer(S, AM, IKs, B, on, sol, sim_true, metric); row.update(res)
                    row['key'] = (max(res['final'], res.get('final_fine', res['final'])) if res['ok'] else 10 + res['final'])
                    if best is None or row['key'] < best[0]['key']: best = (row, us)
                rows.append(row)
    if BATCH:
        outs = BX.transfer_batch(pool, S, AM, IKs, B, [(on_, sol_) for _, on_, sol_ in pending], sim_true, metric) if pending else []
        for (ri, _, _), (us, res) in zip(pending, outs):
            row = rows[ri]; row.update(res); row['key'] = (max(res['final'], res.get('final_fine', res['final'])) if res['ok'] else 10 + res['final'])
            if best is None or row['key'] < best[0]['key']: best = (row, us)
        pool.close()
    for r_ in rows: print('ROW', json.dumps(r_, default=float), flush=True)
    summ = dict(label=a.label, task=nm, seed=seed, summary=True, lp_s=round(t_lp, 1), round_info=rinfo, static_s=round(t_static, 1), wall=round(time.time() - t0, 1),
                n_cand=len(C), n_static_primary=n_primary, n_tried=ntried, n_static_rejected=n_static_rej, n_nlp=len(rows), n_nlp_ok=sum(1 for r_ in rows if r_.get('nlp_ok')),
                nlp_s=round(sum(r_['nlp_s'] for r_ in rows), 1), final=best[0]['final'] if best else None,
                ok=bool(best and best[0]['ok']), robust=bool(best and best[0]['ok'] and best[0].get('final_fine', 9) < 0.01))
    if best is not None: np.savez(os.path.join(PL.RES_DIR, f'{a.label}_{nm}_{seed}.npz'), us=best[1])
    with open(os.path.join(PL.RES_DIR, 'bench.jsonl'), 'a') as fh:
        for r_ in rows + [summ]: fh.write(json.dumps(r_, default=float) + '\n')
    print('SUMMARY', json.dumps(summ, default=float), flush=True)


if __name__ == '__main__': main()
