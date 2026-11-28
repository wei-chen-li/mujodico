"""Classify every knob seed: does the (pre-restoration) iterate reach the goal with real contact or with ghost far-field force?"""
import sys, json, numpy as np, jax, jax.numpy as jp
from mujodico import mjx
from mujodico.examples.benchmark_ippas import make_task
from mujodico.examples.methods import IppasLiftedMultipleShooting, util
from mujodico.trajopt._src.fatrop_ref import ippas
name, a, b, out = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), sys.argv[4]
task = make_task(name, a)
method = IppasLiftedMultipleShooting(task, max_iter=150, record_trace=True)
trans = method.transcription; nu = task.nu; nq, nv = task.model.nq, task.model.nv
f_contact = jax.jit(jax.vmap(lambda x, w: w[nu:] - trans.stage_equality(x, w)))
model = mjx.put_model(task.model, impl='jax', contact_approximation=task.contact_approx, contact_smoothing=trans.contact_smoothing)
data0 = mjx.make_data(model, impl=model.impl)
dpos = jax.jit(jax.vmap(lambda x: mjx.fwd_position(model, data0.replace(qpos=x[:nq], qvel=x[nq:nq+nv]))._impl.contact.dist))
def stats(traj):
    xs, us, cfs = traj['xs'], traj['us'], traj['cfs']
    fcs = np.asarray(f_contact(jp.asarray(xs[:-1]), jp.asarray(np.concatenate([us, cfs], 1))))
    dist = np.asarray(dpos(jp.asarray(xs)))
    return dict(goal=float(util.state_cost(task.Q, task.x_goal, xs[-1], task.quaternion_w_idxs)),
                ncontact=int((dist.min(1) < 0.005).sum()), mindist=float(dist.min()), maxforce=float(np.abs(cfs).max()),
                resid=float(np.abs(cfs - fcs).max()), max_v=float(np.abs(xs[:, nq:nq+2]).max()), max_p=float(np.abs(xs[:, :2]).max()))
print(f"{'seed':>4} {'th0':>7} {'status':>19} {'it_r':>4} | {'goal_pre':>8} {'ncont':>5} {'mindist':>8} {'maxF':>9} {'resid':>8} {'max_v':>8} {'max_p':>6} | {'goal_fin':>8} {'class'}", flush=True)
for seed in range(a, b):
    task = make_task(name, seed); method.update(task)
    S = method.solver.solve(method._params(), task.xs_init, np.concatenate([task.us_init, np.zeros((trans.N, trans.nw - nu))], 1), max_iter=150)
    summ = ippas.IpPasSolver.summarize(S); tr = summ['trace']
    resto = np.flatnonzero(tr[:, 1] == 1)
    it_r = int(tr[resto[0], 0]) if resto.size else -1
    k_pre = it_r - 1 if it_r > 1 else 150
    pre = stats(method.solve({'xs': task.xs_init, 'us': task.us_init}, iterations=k_pre, verbose=False))
    fin = stats(method.solve({'xs': task.xs_init, 'us': task.us_init}, iterations=150, verbose=False))
    cls = ('ghost' if pre['ncontact'] == 0 and pre['goal'] < 0.01 else 'tunnel' if pre['mindist'] < -0.02 else 'contact' if pre['ncontact'] > 0 else 'nocontact')
    row = dict(seed=seed, th0=float(task.x_0[2]), status=summ['status'], it_resto=it_r, pre=pre, fin=fin, cls=cls)
    with open(out, 'a') as f: f.write(json.dumps(row) + '\n')
    print(f"{seed:4d} {task.x_0[2]:7.3f} {summ['status']:>19} {it_r:4d} | {pre['goal']:8.4f} {pre['ncontact']:5d} {pre['mindist']:8.4f} {pre['maxforce']:9.3f} {pre['resid']:8.3f} {pre['max_v']:8.2f} {pre['max_p']:6.2f} | {fin['goal']:8.4f} {cls}", flush=True)
