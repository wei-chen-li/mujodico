"""Fingers-hard: per-phase iterates + mu trace for one-shot single starts (unshifted).
usage: diag_mu.py <mu0> <a:b> <out.npz-prefix>"""
import sys, json, numpy as np, jax, jax.numpy as jp
sys.path.insert(0, '/storage/ice1/5/3/gchou3/mujodico-dev/mujodico_transfer_2026-11-24/mujodico-main-dev/mujodico/docs/handoff_2026-11-14/followup/scripts')
import hard_tasks  # noqa
from mujodico import mjx
from mujodico.examples.benchmark_ippas import make_task
from mujodico.examples.methods import IppasLiftedMultipleShooting, util
mu0 = float(sys.argv[1]); a, b = map(int, sys.argv[2].split(':')); pre = sys.argv[3]
H = json.load(open('/storage/ice1/5/3/gchou3/mujodico-dev/mujodico_transfer_2026-11-24/mujodico-main-dev/mujodico/docs/handoff_2026-11-14/followup/scripts/H3.json'))
kw = {k: v for k, v in H.items() if k != 'starts'}
kw['smoothing_schedule'][0]['mu_init'] = mu0
kw['record_trace'] = True; kw['max_iter'] = 100
T = 'FingersSphere2dRandomizedHardLong'
m = None
for seed in range(a, b):
    task = make_task(T, seed)
    if m is None:
        m = IppasLiftedMultipleShooting(task, **kw); truem = IppasLiftedMultipleShooting(task)
        mj = task.model
        print('joints', [mj.joint(i).name for i in range(mj.njnt)], 'ranges', mj.jnt_range.tolist(), 'nq', mj.nq, flush=True)
        model = mjx.put_model(mj, impl='jax', contact_approximation=task.contact_approx, contact_smoothing=1e-6)
        d0 = mjx.make_data(model, impl=model.impl); nq, nv = mj.nq, mj.nv
        dist_fn = jax.jit(jax.vmap(lambda x: mjx.fwd_position(model, d0.replace(qpos=x[:nq], qvel=x[nq:nq+nv]))._impl.contact.dist))
    else:
        m.update(task); truem.update(task)
    caps = []
    orig = m.solver.solve
    def wrap(params, x, w, max_iter=None, _o=orig):
        S = _o(params, x, w, max_iter=max_iter)
        tr = np.asarray(m.solver.summarize(S).get('trace', np.zeros((0, 12))))
        caps.append(dict(x=np.asarray(S.cur.x), w=np.asarray(S.cur.w), trace=tr))
        return S
    m.solver.solve = wrap
    xs0 = np.tile(np.asarray(task.x_0), (task.horizon + 1, 1))
    r = m.solve({'xs': xs0, 'us': np.zeros((task.horizon, task.nu))}, iterations=100, verbose=False)
    m.solver.solve = orig
    out = {}
    for i, c in enumerate(caps):
        us = c['w'][:, :task.nu]
        xt, _ = truem.rollout(c['x'][0], us, 0.0)
        out[f'x{i}'] = c['x']; out[f'w{i}'] = c['w']; out[f'tr{i}'] = c['trace']; out[f'xt{i}'] = xt
        out[f'dist{i}'] = np.asarray(dist_fn(jp.asarray(c['x'][:-1])))
        g = float(util.state_cost(task.Q, task.x_goal, xt[-1], task.quaternion_w_idxs))
        print(seed, 'phase', i, 'true_goal %.3g' % g, 'mu_end %.1e' % (10 ** c['trace'][-1, 5] if len(c['trace']) else np.nan),
              'plan_angle %.2f true_angle %.2f goal_angle %.2f' % (c['x'][-1, 6], xt[-1, 6], task.x_goal[6]), flush=True)
    out['xg'] = task.x_goal; out['x0'] = task.x_0
    np.savez(f'{pre}_{seed}.npz', **out)
