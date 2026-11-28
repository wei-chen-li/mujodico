"""Existence test: solve, roll out physics from the solution's controls, re-solve warm-started from the rollout.
usage: roll.py <Task> <seeds> '<method kwargs json>' '<list of resolve schedules json>' [out.jsonl] [save_dir]"""
import sys, os, json, time, numpy as np, jax, jax.numpy as jp
from mujodico.examples.benchmark_ippas import make_task
from mujodico.examples.methods import IppasLiftedMultipleShooting, util

name, seeds_, kw, resolves = sys.argv[1], sys.argv[2], json.loads(sys.argv[3]), json.loads(sys.argv[4])
out = sys.argv[5] if len(sys.argv) > 5 else None
sd = sys.argv[6] if len(sys.argv) > 6 else None
seeds = [int(s) for s in seeds_.split(',')]
_ph = [IppasLiftedMultipleShooting._phase(q) for q in kw['smoothing_schedule'] + [p for r in resolves for p in r]]
kw.setdefault('max_iter', max(int(q['iters']) for q in _ph))
method = None


def emit(row):
    print(json.dumps(row), flush=True)
    if out:
        with open(out, 'a') as f: f.write(json.dumps(row) + '\n')


for seed in seeds:
    task = make_task(name, seed)
    if method is None:
        method = IppasLiftedMultipleShooting(task, **kw)
        base_sched = method.smoothing_schedule
        trans = method.transcription; nu = task.nu
        eps0 = trans.contact_smoothing

        @jax.jit
        def rollout(x0, us, eps):
            def f(x, u):
                cf = -trans.stage_equality(x, jp.concatenate([u, jp.zeros(trans.nw - nu)]), None, eps)
                xn = trans.dynamics(x, jp.concatenate([u, cf]))
                return xn, (xn, cf)
            _, (xs, cfs) = jax.lax.scan(f, x0, us)
            return jp.concatenate([x0[None], xs]), cfs

        @jax.jit
        def resid_fn(xs, us, cfs, eps):
            fc = jax.vmap(lambda x, u: -trans.stage_equality(x, jp.concatenate([u, jp.zeros(trans.nw - nu)]), None, eps))(xs[:-1], us)
            return jp.abs(cfs - fc).max()
    else:
        method.update(task)
    ge = lambda xs: float(util.state_cost(task.Q, task.x_goal, xs[-1], task.quaternion_w_idxs))

    method.smoothing_schedule = base_sched
    tic = time.perf_counter()
    r = method.solve({'xs': task.xs_init, 'us': task.us_init}, iterations=1, verbose=False)
    t = time.perf_counter() - tic
    xs, us, cfs = r['xs'], r['us'], r['cfs']
    res = float(resid_fn(jp.asarray(xs), jp.asarray(us), jp.asarray(cfs), eps0))
    xr, cr = (np.asarray(a) for a in rollout(jp.asarray(xs[0]), jp.asarray(us), eps0))
    nq = task.model.nq
    row = dict(task=name, seed=seed, stage='solve', goal=ge(xs), resid=res, time=t, status=r['status'],
               roll_goal=ge(xr), roll_dev_q=float(np.abs(xr[:, :nq] - xs[:, :nq]).max()),
               roll_dev_q_end=float(np.abs(xr[-1, :nq] - xs[-1, :nq]).max()),
               cf_sum=float(np.abs(cfs).sum()), roll_cf_sum=float(np.abs(cr).sum()))
    emit(row)
    if sd:
        os.makedirs(sd, exist_ok=True)
        np.savez(f'{sd}/{name}_{seed}.npz', xs=xs, us=us, cfs=cfs, xr=xr, cr=cr)
    for i, sched in enumerate(resolves):
        method.smoothing_schedule = sched
        tic = time.perf_counter()
        r2 = method.solve({'xs': xr, 'us': us, 'cfs': cr}, iterations=1, verbose=False)
        t2 = time.perf_counter() - tic
        x2, u2, c2 = r2['xs'], r2['us'], r2['cfs']
        res2 = float(resid_fn(jp.asarray(x2), jp.asarray(u2), jp.asarray(c2), eps0))
        emit(dict(task=name, seed=seed, stage=f'resolve{i}', goal=ge(x2), resid=res2, time=t2, status=r2['status'],
                  it=r2['iterations'], phases=[p['status'] for p in method.phases],
                  vmax=float(np.abs(x2[:, nq:]).max()), cf_sum=float(np.abs(c2).sum())))
