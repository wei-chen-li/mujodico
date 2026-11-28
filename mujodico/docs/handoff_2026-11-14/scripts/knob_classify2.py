"""classify knob seeds under solver/model variants. usage: knob_classify2.py <seeds csv> <label> <options json> [farcap]"""
import sys, json, numpy as np, jax, jax.numpy as jp
if len(sys.argv) > 4 and sys.argv[4] == 'farcap':
    sys.path.insert(0, '<RESULTS_DIR>'); import farcap_patch
from mujodico import mjx
from mujodico.examples.benchmark_ippas import make_task
from mujodico.examples.methods import IppasLiftedMultipleShooting, util
from mujodico.trajopt._src.fatrop_ref import ippas
seeds = [int(s) for s in sys.argv[1].split(',')]; label = sys.argv[2]; opts = json.loads(sys.argv[3])
task = make_task('PushSquareKnobTable', seeds[0])
method = IppasLiftedMultipleShooting(task, max_iter=150, record_trace=True, **opts)
trans = method.transcription; nu = task.nu; nq, nv = task.model.nq, task.model.nv
model = mjx.put_model(task.model, impl='jax', contact_approximation=task.contact_approx, contact_smoothing=trans.contact_smoothing)
data0 = mjx.make_data(model, impl=model.impl)
dpos = jax.jit(jax.vmap(lambda x: mjx.fwd_position(model, data0.replace(qpos=x[:nq], qvel=x[nq:nq+nv]))._impl.contact.dist))
print(f'LABEL {label}'); print(f"{'seed':>4} {'status':>19} {'it_r':>4} {'goal_fin':>8} {'ncont':>5} {'mindist':>8} {'maxF':>9} {'max_v':>9} {'class'}", flush=True)
for seed in seeds:
    task = make_task('PushSquareKnobTable', seed); method.update(task)
    S = method.solver.solve(method._params(), task.xs_init, np.concatenate([task.us_init, np.zeros((trans.N, trans.nw - nu))], 1), max_iter=150)
    summ = ippas.IpPasSolver.summarize(S); tr = summ['trace']; resto = np.flatnonzero(tr[:, 1] == 1)
    it_r = int(tr[resto[0], 0]) if resto.size else -1
    k = it_r - 1 if it_r > 1 else 150
    traj = method.solve({'xs': task.xs_init, 'us': task.us_init}, iterations=k, verbose=False)
    xs, cfs = traj['xs'], traj['cfs']; dist = np.asarray(dpos(jp.asarray(xs)))
    fin = method.solve({'xs': task.xs_init, 'us': task.us_init}, iterations=150, verbose=False)
    ge = float(util.state_cost(task.Q, task.x_goal, fin['xs'][-1], task.quaternion_w_idxs))
    gpre = float(util.state_cost(task.Q, task.x_goal, xs[-1], task.quaternion_w_idxs))
    ncont = int((dist.min(1) < 0.005).sum())
    cls = 'ghost' if ncont == 0 and gpre < 0.01 else 'tunnel' if dist.min() < -0.02 else 'contact' if ncont > 0 else 'nocontact'
    print(f"{seed:4d} {summ['status']:>19} {it_r:4d} {ge:8.4f} {ncont:5d} {dist.min():8.4f} {np.abs(cfs).max():9.3f} {np.abs(xs[:, nq:nq+2]).max():9.2f} {cls}", flush=True)
