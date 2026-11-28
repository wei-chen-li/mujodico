"""Run one configuration on a task over seeds; print JSON rows with validity metrics.
usage: xp.py <Task> <a:b> <label> '<method kwargs json>' [iters] [out.jsonl]"""
import sys, json, time, numpy as np, jax, jax.numpy as jp
from mujodico import mjx
from mujodico.examples.benchmark_ippas import make_task
from mujodico.examples.methods import IppasLiftedMultipleShooting, util
from mujodico.trajopt._src.transcriptions import _extract_contact_indices
import os as _os, sys as _sys
_sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))
import hard_tasks  # noqa: F401  (registers harder variants)
HOLD = _os.environ.get('INIT') == 'hold'

name, rng_, label, kw = sys.argv[1], sys.argv[2], sys.argv[3], json.loads(sys.argv[4])
iters = int(sys.argv[5]) if len(sys.argv) > 5 else 150
out = sys.argv[6] if len(sys.argv) > 6 else None
if ':' in rng_:
    a, b = (int(v) for v in rng_.split(':')); seeds = range(a, b)
else:
    seeds = [int(v) for v in rng_.split(',')]
_ph = [IppasLiftedMultipleShooting._phase(q) for q in (kw.get('smoothing_schedule') or [])]
kw.setdefault('max_iter', max([iters] + [int(q['iters']) for q in _ph]))
method = None
for seed in seeds:
    task = make_task(name, seed)
    if method is None:
        method = IppasLiftedMultipleShooting(task, **kw)
        trans = method.transcription; nu = task.nu; nq, nv = task.model.nq, task.model.nv
        model = mjx.put_model(task.model, impl='jax', contact_approximation=task.contact_approx, contact_smoothing=1e-6)
        cf_addr, contacts = _extract_contact_indices(model)
        starts = [c.cf_index for c in contacts] + [cf_addr.size]
        rows_of = [np.arange(starts[i], starts[i + 1]) for i in range(len(contacts))]
        d0 = mjx.make_data(model, impl=model.impl)
        dist_fn = jax.jit(jax.vmap(lambda x: mjx.fwd_position(model, d0.replace(qpos=x[:nq], qvel=x[nq:nq+nv]))._impl.contact.dist))
        def law(x, w, eps):
            return w[nu:] - trans.stage_equality(x, w, None, eps)
        law_fn = jax.jit(jax.vmap(law, in_axes=(0, 0, None)))
        truem = IppasLiftedMultipleShooting(task)  # unsmoothed-law replay (legacy law at smoothing 0)
    else:
        method.update(task); truem.update(task)
    tic = time.perf_counter()
    xs0 = np.tile(np.asarray(task.x_0), (task.horizon + 1, 1)) if HOLD else task.xs_init
    r = method.solve({'xs': xs0, 'us': task.us_init}, iterations=iters, verbose=False)
    t = time.perf_counter() - tic
    xs, us, cfs = r['xs'], r['us'], r['cfs']
    w = np.concatenate([us, cfs], 1)
    mult = getattr(method, 'returned_smoothing', None)
    if mult is None:
        mult = method._phase(method.smoothing_schedule[-1]).get('smoothing', 1.0) if method.smoothing_schedule else 1.0
    fc = np.asarray(law_fn(jp.asarray(xs[:-1]), jp.asarray(w), trans.contact_smoothing * mult))
    resid = float(np.abs(cfs - fc).max())
    dist = np.asarray(dist_fn(jp.asarray(xs[:-1])))  # (N, ncon)
    imp = np.stack([np.abs(cfs[:, rr]).sum(1) for rr in rows_of], 1)  # (N, ncon)
    tot = imp.sum(); far = imp[dist > 0.01].sum()
    far_frac = float(far / max(tot, 1e-12))
    ncont = int((dist.min(1) < 0.005).sum())
    vmax = float(np.abs(xs[:, nq:nq+nv]).max())
    ge = float(util.state_cost(task.Q, task.x_goal, xs[-1], task.quaternion_w_idxs))
    xt, _ = truem.rollout(xs[0], us, 0.0)
    true_goal = float(util.state_cost(task.Q, task.x_goal, xt[-1], task.quaternion_w_idxs))
    true_dq = float(np.abs(xt[:, :nq] - xs[:, :nq]).max())
    xsm, _ = method.rollout(xs[0], us, mult)
    import lqr_eval
    if not hasattr(method, '_lin'):
        method._lin = IppasLiftedMultipleShooting(task, far_field_margin=method.far_field_margin, match_lookahead=True)
    else:
        method._lin.update(task)
    xc = lqr_eval.tvlqr_true(method._lin, truem, task, xs, us, trans.contact_smoothing * mult)
    lqr_goal = float(util.state_cost(task.Q, task.x_goal, xc[-1], task.quaternion_w_idxs)) if np.isfinite(xc).all() else float('inf')
    sm_goal = float(util.state_cost(task.Q, task.x_goal, xsm[-1], task.quaternion_w_idxs))
    per_start = []
    for (xs_i, us_i, cfs_i, m_i) in getattr(method, 'start_results', None) or []:
        m_i = 1.0 if m_i is None else m_i
        sc = lambda x: float(util.state_cost(task.Q, task.x_goal, x, task.quaternion_w_idxs))
        w_i = np.concatenate([us_i, cfs_i], 1)
        fc_i = np.asarray(law_fn(jp.asarray(xs_i[:-1]), jp.asarray(w_i), trans.contact_smoothing * m_i))
        xt_i, _ = truem.rollout(xs_i[0], us_i, 0.0)
        xsm_i, _ = method.rollout(xs_i[0], us_i, m_i)
        xc_i = lqr_eval.tvlqr_true(method._lin, truem, task, xs_i, us_i, trans.contact_smoothing * m_i)
        per_start.append(dict(goal=sc(xs_i[-1]), true_goal=sc(xt_i[-1]), smooth_replay_goal=sc(xsm_i[-1]),
                              lqr_goal=sc(xc_i[-1]) if np.isfinite(xc_i).all() else float('inf'),
                              resid=float(np.abs(cfs_i - fc_i).max()), mult=m_i,
                              objective=method.objective(xs_i, w_i),
                              objective_replay=method.objective(xsm_i, np.concatenate([us_i, method.rollout(xs_i[0], us_i, m_i)[1]], 1))))
    ok = ge < 0.01
    valid = ok and resid < 0.05 and far_frac < 0.05 and ncont > 0
    row = dict(task=name, label=label, seed=seed, init='hold' if HOLD else 'default', goal=ge, ok=ok, valid=valid, resid=resid, far_frac=far_frac,
               ncont=ncont, vmax=vmax, status=r['status'], it=r['iterations'], resto=r['restorations'], time=t,
               phases=getattr(method, 'phases', None), returned=getattr(method, 'returned', None),
               true_goal=true_goal, true_ok=true_goal < 0.01, lqr_goal=lqr_goal, lqr_ok=lqr_goal < 0.01, ret_smoothing=mult, start_used=getattr(method, 'start_used', None), starts=getattr(method, 'start_summary', None), true_dq=true_dq, smooth_replay_goal=sm_goal, per_start=per_start)
    import os
    sd = os.environ.get('SAVE_DIR')
    if sd:
        os.makedirs(sd, exist_ok=True)
        tr = [np.asarray(method.solver.summarize(method.last_state).get('trace', np.zeros((0, 12))))]
        np.savez(f'{sd}/{label}_{name}_{seed}.npz', xs=xs, us=us, cfs=cfs, fc=fc, dist=dist, trace=tr[0], mult=mult)
    print(json.dumps(row), flush=True)
    if out:
        with open(out, 'a') as f: f.write(json.dumps(row) + '\n')
