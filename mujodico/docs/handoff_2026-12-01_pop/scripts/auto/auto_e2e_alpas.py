"""auto_e2e.py with the abstract-model solves replaced by batched ALPAS screening + IPOPT finetune (S1).

Candidate loop (same candidates, same order, same acceptance and transfer as auto_e2e.main):
  1. collect candidates in score order that pass the static grasp check, in waves of (top - accepted) candidates (ntry cap);
  2. every (candidate, env schedule) problem of the wave -> one batched ALPAS call (GPU);
  3. IPOPT finetune of each problem from its ALPAS point (warm start, all variables); ALPAS points that are far from
     feasible (pinf > S1_FT_PINF) get IPOPT from the standard initial guess instead (fallback, = the IPOPT-only path);
     if the finetune does not end accepted but the ALPAS point was (scaled violation < ACCEPT_VIOL), the ALPAS plan is kept;
     all IPOPT solves use CasADi expand=True (SX evaluation; same NLP);
  4. interleaving rounds (auto_e2e.INTERLEAVE) batched across the wave's problems the same way;
  5. every accepted plan of every round -> auto_e2e.transfer; best rollout kept (as auto_e2e).
  python auto_e2e_alpas.py <Task:seed> [--label L] [--cand 256] [--try 4] [--top 2]
"""
import os, sys, json, time, argparse
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
if os.environ.get('S1_FROZEN', '0') == '1':   # (dev only) pin abstract.py to the S1 frozen copy (shared file under concurrent edits)
    import importlib.util as _iu
    _sp = _iu.spec_from_file_location('abstract', os.path.join(os.path.dirname(os.path.abspath(__file__)), 's1_abstract_frozen.py'))
    _ab = _iu.module_from_spec(_sp); sys.modules['abstract'] = _ab; _sp.loader.exec_module(_ab)
import alpas_screen as AS      # before jax: x64
FT_PINF = float(os.environ.get('S1_FT_PINF', '1e-3'))     # ALPAS max primal residual above which the finetune starts cold
FT_MODE = os.environ.get('S1_FT', 'warm')                 # warm (finetune from ALPAS) | none (ALPAS only) | cold (no ALPAS: IPOPT+expand reference)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('task'); ap.add_argument('--label', default='S1'); ap.add_argument('--cand', type=int, default=256)
    ap.add_argument('--try', dest='ntry', type=int, default=4); ap.add_argument('--top', type=int, default=2); ap.add_argument('--K', type=int, default=12)
    a = ap.parse_args()
    import jax
    jax.config.update('jax_default_device', jax.devices('cpu')[0])   # everything but ALPAS stays on CPU (as bench.sh)
    import plan as PL, lp as L, abstract as AB, auto_e2e as E, objpath
    import xfer_tool  # noqa: F401
    import tgate_patch, truestep_patch; tgate_patch.enable(0.5e-3, 'true'); truestep_patch.enable()
    from simtools import sim_true, metric
    from scene import Scene, load_task
    from kin import Kin
    nm, _, sd = a.task.partition(':'); seed = int(sd or 0); t0 = time.time()
    S = Scene(load_task(nm, seed)); S.seed = seed; K_ = Kin(S, 2000); B = L.build(S, K_, Kreg=a.K); AM = AB.AbstractModel(S, K_); IKs = PL.IK(S, K_)
    m = S.m; T = S.task.horizon * m.opt.timestep
    way, way_info = objpath.plan(S, AM)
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
    t_pw = time.time()
    if FT_MODE != 'cold' and len(C): AS.prewarm(AM, T, C[0].shape[0])   # ALPAS device / solver setup overlaps the static checks
    scored = sorted(((PL.mode_fixed(PL.for_sequence(B, c), c), c) for c in C),
                    key=lambda z: z[0][1] + PL.LATE_W * PL.for_sequence(B, z[1])['k_lift'] + PL.SPREAD_W * PL.closing_spread(B, z[1]))
    Pn = len(B['R']); seen_free = set(); n_static_rej = 0; ntried = 0; it_c = iter(scored)
    rows = []; best = None; t_nlp = dict(alpas=0.0, ipopt=0.0, static=0.0)

    def accepted(sol):
        v = AS.vmax(sol); return v, (sol['status'] == 'Solve_Succeeded' or v < E.ACCEPT_VIOL)

    def solve_set(probs, specs):
        """ALPAS batch + finetune for a list of specs -> list of (sol, vmax, ok, alpas_sol)."""
        t = time.time()
        if FT_MODE == 'cold':   # reference: no ALPAS, every problem IPOPT cold (with the S1 CasADi options)
            al = [dict(status='skipped', iters=0, pinf=float('nan'), viol_by_group={'-': 1e9}) for _ in specs]
        else: al = AS.solve_batch(AM, specs, T, log=None)
        t_nlp['alpas'] += time.time() - t; print(f'ALPAS batch {len(specs)} problems {time.time() - t:.1f}s', flush=True)
        out = []
        for sp, s in zip(specs, al):
            t = time.time(); va, oka = accepted(s)
            if FT_MODE == 'none' and np.isfinite(s['pinf']) and s['pinf'] <= FT_PINF: f = s   # ALPAS plan as is
            elif FT_MODE != 'none' and np.isfinite(s['pinf']) and s['pinf'] <= FT_PINF:
                f = AS.finetune(AM, sp, s, T, max_iter=E.NLP_ITERS)
                if AS.KEEP_ALPAS and not accepted(f)[1] and oka: f = dict(s, ft_status=f['status'])   # finetune lost an accepted ALPAS plan: keep ALPAS
            else: f = AS.cold(AM, sp, T, max_iter=E.NLP_ITERS)                    # ALPAS far from feasible: IPOPT path
            t_nlp['ipopt'] += time.time() - t
            v, ok = accepted(f); out.append((f, v, ok, s, time.time() - t))
        return out

    while ntried < a.ntry:
        n_acc = sum(1 for r_ in rows if r_.get('nlp_ok') and not r_.get('round'))
        if n_acc >= a.top: break
        want = -(-(a.top - n_acc) // len(E.SWITCH_JITTER)); wave = []; nw = 0   # candidates this wave (serial: stop once `top` round-0 plans accepted)
        t = time.time()
        for (rmf, sl), c in it_c:
            on = c < Pn
            pts = np.array([B['R'][c[-1, i]]['c_body'] if c[-1, i] < Pn else np.zeros(3) for i in range(c.shape[1])])
            nrm = np.array([B['R'][c[-1, i]]['n'] if c[-1, i] < Pn else np.zeros(3) for i in range(c.shape[1])])
            ok_g, gp, gr, gc = AM.static_grasp(on[-1], nrm)
            if not ok_g:
                ok_g, gp, gr, gc = AM.static_grasp(on[-1], nrm, ncos=-1.0)
                if not ok_g or tuple(on[-1]) in seen_free: n_static_rej += 1; continue
                seen_free.add(tuple(on[-1]))
            npath = E.nominal_path(S, AM, B, c, way)
            for env in E.env_schedules(S, AM, B, c, npath):
                wave.append(dict(c=c, on=on, pts=pts, nrm=nrm, grasp0=(gp, gr, gc), env=env, objp0=[p_ for p_, _ in npath], cur=npath))
            ntried += 1; nw += 1
            if nw >= want or ntried >= a.ntry: break
        t_nlp['static'] += time.time() - t
        if not wave: break
        # round 0 + interleaving rounds, batched across the wave
        res = solve_set(None, wave); chains = [[(w, r_)] for w, r_ in zip(wave, res)]
        live = list(range(len(wave)))
        for rnd in range(1, E.INTERLEAVE + 1):
            nxt, specs = [], []
            for j in live:
                w, (ps, _, _, _, _) = chains[j][-1]
                dev = max(float(np.linalg.norm(ps['obj_p'][k] - w['cur'][k][0])) for k in range(len(w['cur'])))
                if dev < E.INTERLEAVE_TOL: continue
                cur = [(ps['obj_p'][k], ps['obj_R'][k]) for k in range(len(w['cur']))]
                env2 = next((e_ for e_ in E.env_schedules(S, AM, B, w['c'], cur) if e_['jitter'] == w['env']['jitter']), w['env'])
                if (~(np.asarray(env2['on']).any(1) | w['on'].any(1))).any():   # a knot with neither support nor contact (auto_e2e: CasADi rejects)
                    print('INTERLEAVE round', rnd, 'schedule infeasible to build', flush=True); continue
                w2 = dict(w, env=env2, objp0=[p_ for p_, _ in cur], cur=cur); nxt.append(j); specs.append(w2)
            if not specs: break
            for j, w2, r_ in zip(nxt, specs, solve_set(None, specs)): chains[j].append((w2, r_))
            live = nxt
        for ch in chains:
            for rnd, (w, (sol, vmax, nlp_ok, asol, dt_)) in enumerate(ch):
                c, on, env = w['c'], w['on'], w['env']
                row = dict(label=a.label, task=nm, seed=seed, grasp=[int(v) for v in c[-1]], jitter=env['jitter'], round=rnd,
                           viol_groups={k_: v_ for k_, v_ in sol.get('viol_by_group', {}).items() if v_ > 1e-3}, robot_on=[[int(v) for v in r_] for r_ in on.T],
                           env_on=[[int(v) for v in r_] for r_ in np.asarray(env['on']).T], nlp=sol['status'], nlp_iters=sol['iters'], nlp_s=round(dt_, 1),
                           solver=sol.get('solver'), alpas=asol['status'], alpas_iters=asol['iters'], alpas_pinf=asol['pinf'], alpas_vmax=AS.vmax(asol),
                           nlp_viol=vmax, nlp_ok=bool(nlp_ok), plan_goal_err=float(np.linalg.norm(sol['obj_p'][-1] - S.objects[0]['goal'][:3])),
                           base_rot_max=float(np.linalg.norm(sol['base_rv'], axis=1).max()), f_robot=[round(float(np.linalg.norm(v)), 3) for kk, v in sorted(sol['forces'].items(), key=str)][:12])
                if nlp_ok:
                    us, res_ = E.transfer(S, AM, IKs, B, on, sol, sim_true, metric); row.update(res_)
                    row['key'] = (max(res_['final'], res_.get('final_fine', res_['final'])) if res_['ok'] else 10 + res_['final'])
                    if best is None or row['key'] < best[0]['key']: best = (row, us)
                rows.append(row); print('ROW', json.dumps(row, default=float), flush=True)
    summ = dict(label=a.label, task=nm, seed=seed, summary=True, lp_s=round(t_lp, 1), wall=round(time.time() - t0, 1), n_tried=ntried, n_static_rejected=n_static_rej,
                n_nlp_ok=sum(1 for r_ in rows if r_.get('nlp_ok')), final=best[0]['final'] if best else None,
                ok=bool(best and best[0]['ok']), robust=bool(best and best[0]['ok'] and best[0].get('final_fine', 9) < 0.01),
                alpas_s=round(t_nlp['alpas'], 1), ipopt_s=round(t_nlp['ipopt'], 1), abstract_s=round(t_nlp['alpas'] + t_nlp['ipopt'], 1), static_s=round(t_nlp['static'], 1), alpas_prewarm_s=round(sum(AS.PREWARM_S), 1))
    if best is not None: np.savez(os.path.join(PL.RES_DIR, f'{a.label}_{nm}_{seed}.npz'), us=best[1])
    with open(os.path.join(PL.RES_DIR, 'bench.jsonl'), 'a') as fh:
        for r_ in rows + [summ]: fh.write(json.dumps(r_, default=float) + '\n')
    print('SUMMARY', json.dumps(summ, default=float), flush=True)


if __name__ == '__main__': main()
