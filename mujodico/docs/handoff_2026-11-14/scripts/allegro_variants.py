"""Allegro variants. usage: allegro_variants.py <Task> <a:b> <variant: base|cfinit|exact|cfinit_exact|determinism> [iters]"""
import sys, time, json, numpy as np, jax, jax.numpy as jp
from mujodico.examples.benchmark_ippas import make_task
from mujodico.examples.methods import IppasLiftedMultipleShooting, util
from mujodico.trajopt._src.fatrop_ref import ippas
name, rng_, var = sys.argv[1], sys.argv[2], sys.argv[3]; iters = int(sys.argv[4]) if len(sys.argv) > 4 else 150
a, b = (int(v) for v in rng_.split(':'))
opts = {'gauss_newton': False} if 'exact' in var else {}
method = None; rows = []
for seed in range(a, b):
    task = make_task(name, seed)
    if method is None:
        method = IppasLiftedMultipleShooting(task, max_iter=iters, record_trace=True, **opts)
        trans = method.transcription; nu = task.nu; nq = task.model.nq
        f_contact = jax.jit(jax.vmap(lambda x, w: w[nu:] - trans.stage_equality(x, w)))
    else:
        method.update(task)
    xs0, us0 = task.xs_init, task.us_init
    cfs0 = np.zeros((trans.N, trans.nw - nu))
    if 'cfinit' in var:   # lifted forces initialized from the physical contact forces along the initial trajectory
        cfs0 = np.asarray(f_contact(jp.asarray(xs0[:-1]), jp.asarray(np.concatenate([us0, cfs0], 1))))
    ws0 = np.concatenate([us0, cfs0], 1)
    reps = 2 if var == 'determinism' else 1
    for r in range(reps):
        tic = time.time()
        S = method.solver.solve(method._params(), xs0, ws0, max_iter=iters)
        summ = ippas.IpPasSolver.summarize(S); tr = summ['trace']
        xs, w = np.asarray(S.cur.x), np.asarray(S.cur.w)
        ge = float(util.state_cost(task.Q, task.x_goal, xs[-1], task.quaternion_w_idxs))
        fcs = np.asarray(f_contact(jp.asarray(xs[:-1]), jp.asarray(w)))
        resid = float(np.abs(w[:, nu:] - fcs).max())
        resto = int((tr[:, 1] == 1).sum())
        row = dict(seed=seed, rep=r, goal=ge, status=summ['status'], resto_rows=resto, resid=resid, inf_pr=float(tr[-1, 3]), min_inf_pr=float(tr[:, 3].min()), maxF=float(np.abs(w[:, nu:]).max()), t=time.time() - tic)
        rows.append(row); print(json.dumps(row), flush=True)
ge = np.array([r['goal'] for r in rows]); rs = np.array([r['resid'] for r in rows])
print(f"SUMMARY {name} {var} n={len(rows)} success={np.mean(ge<0.01)*100:.1f}% success&consistent(resid<0.05)={np.mean((ge<0.01)&(rs<0.05))*100:.1f}% median_goal={np.median(ge):.4f} entered_resto={np.mean([r['resto_rows']>0 for r in rows])*100:.0f}% mean_min_inf_pr={np.mean([r['min_inf_pr'] for r in rows]):.3f}", flush=True)
