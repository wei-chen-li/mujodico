"""Closed-loop check: track each plan with time-varying LQR (linearized through
the planning contact law at smoothing multiplier `mult`) and simulate the
TRUE law (smoothing 0, no far-field cap). Also reports open-loop true replay.
usage: tvlqr.py <Task> <npz glob> <mult> [out.jsonl] [label]"""
import sys, glob, json, re, numpy as np, jax, jax.numpy as jp
from mujodico.examples.benchmark_ippas import make_task
from mujodico.examples.methods import IppasLiftedMultipleShooting, util

name, pat, mult = sys.argv[1], sys.argv[2], float(sys.argv[3])
out = sys.argv[4] if len(sys.argv) > 4 else None
label = sys.argv[5] if len(sys.argv) > 5 else ''
files = sorted([f for f in glob.glob(pat) if not f.endswith('.true.npz')], key=lambda f: int(re.findall(r'_(\d+)\.npz$', f)[0]))
plan = true = None
for f in files:
    seed = int(re.findall(r'_(\d+)\.npz$', f)[0])
    t = make_task(name, seed)
    if plan is None:
        plan = IppasLiftedMultipleShooting(t, far_field_margin=0.01, match_lookahead=True)
        true = IppasLiftedMultipleShooting(t)
        nu, nq, nx = t.nu, t.model.nq, t.model.nq + t.model.nv
        def step_fn(m):
            tr = m.transcription
            def g(x, u, eps):
                cf = -tr.stage_equality(x, jp.concatenate([u, jp.zeros(tr.nw - nu)]), None, eps)
                return tr.dynamics(x, jp.concatenate([u, cf]))
            return g
        g_plan, g_true = step_fn(plan), step_fn(true)
        jac = jax.jit(jax.vmap(jax.jacfwd(g_plan, argnums=(0, 1)), in_axes=(0, 0, None)))
        ulb, uub = (np.asarray(b) for b in t.u_bounds)

        @jax.jit
        def closed_loop(xs, us, K, eps_true):
            def body(x, k):
                u = jp.clip(us[k] + K[k] @ (x - xs[k]), ulb, uub)
                xn = g_true(x, u, eps_true)
                return xn, xn
            _, X = jax.lax.scan(body, xs[0], jp.arange(us.shape[0]))
            return jp.concatenate([xs[:1], X])
    else:
        plan.update(t); true.update(t)
    z = np.load(f)
    xs, us = z['xs'], z['us']
    if xs.shape[1] != nx:  # quaternion states: skip (tangent-space LQR not implemented)
        pass
    eps = plan.transcription.contact_smoothing * mult
    A, B = (np.asarray(a) for a in jac(jp.asarray(xs[:-1]), jp.asarray(us), eps))
    n = xs.shape[1]
    Qd = np.diag(np.r_[np.ones(nq), 0.1 * np.ones(n - nq)]); R = 1e-2 * np.eye(nu)
    P = 10 * Qd; K = np.zeros((len(us), nu, n))
    for k in range(len(us) - 1, -1, -1):
        Ak, Bk = A[k], B[k]
        S = R + Bk.T @ P @ Bk
        K[k] = -np.linalg.solve(S, Bk.T @ P @ Ak)
        P = Qd + Ak.T @ P @ (Ak + Bk @ K[k]); P = 0.5 * (P + P.T)
    ge = lambda x: float(util.state_cost(t.Q, t.x_goal, x[-1], t.quaternion_w_idxs))
    xo, _ = true.rollout(xs[0], us, 0.0)
    xc = np.asarray(closed_loop(jp.asarray(xs), jp.asarray(us), jp.asarray(K), 0.0))
    row = dict(task=name, seed=seed, label=label, plan_goal=ge(xs), open_true_goal=ge(xo),
               lqr_true_goal=ge(xc), lqr_dq=float(np.abs(xc[:, :nq] - xs[:, :nq]).max()),
               lqr_nan=bool(~np.isfinite(xc).all()))
    print(json.dumps(row), flush=True)
    if out:
        with open(out, 'a') as fh: fh.write(json.dumps(row) + '\n')
