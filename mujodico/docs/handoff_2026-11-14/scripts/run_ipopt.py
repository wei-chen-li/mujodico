"""IPOPT lifted multiple shooting cross-check. usage: run_ipopt.py <Task> <seeds csv> <iters>"""
import sys, time, json, numpy as np, jax, jax.numpy as jp
import cyipopt
cyipopt.IPOPT_VERSION = (3, 14, 0)   # local IPOPT is 3.11.9: skip the version gate and the iterate callback
from mujodico.trajopt._src import abstract_nlp_model as _anm
_anm._CyIpoptCallbacks.intermediate = lambda self, *a, **k: True
from mujodico import mjx
from mujodico.examples.benchmark_ippas import make_task
from mujodico.examples.methods import IpoptLiftedMultipleShooting, util
name, seeds, iters = sys.argv[1], [int(s) for s in sys.argv[2].split(',')], int(sys.argv[3])
method = None
for seed in seeds:
    task = make_task(name, seed)
    if method is None:
        method = IpoptLiftedMultipleShooting(task)
        trans = method.transcription; nq, nv = task.model.nq, task.model.nv
        model = mjx.put_model(task.model, impl='jax', contact_approximation=task.contact_approx, contact_smoothing=trans.contact_smoothing)
        data0 = mjx.make_data(model, impl=model.impl)
        dpos = jax.jit(jax.vmap(lambda x: mjx.fwd_position(model, data0.replace(qpos=x[:nq], qvel=x[nq:nq+nv]))._impl.contact.dist))
        nu = task.nu
        f_contact = jax.jit(jax.vmap(lambda x, w: w[nu:] - trans.stage_equality(x, w)))
    else:
        method.update(task)
    tic = time.time()
    traj = method.solve({'xs': task.xs_init, 'us': task.us_init}, iterations=iters, verbose=False)
    dt = time.time() - tic
    xs, us, cfs = traj['xs'], traj['us'], traj['cfs']
    ge = float(util.state_cost(task.Q, task.x_goal, xs[-1], task.quaternion_w_idxs))
    dist = np.asarray(dpos(jp.asarray(xs)))
    fcs = np.asarray(f_contact(jp.asarray(xs[:-1]), jp.asarray(np.concatenate([us, cfs], 1))))
    info = traj.get('info', {})
    print(f"IPOPT {name} seed={seed} goal_err={ge:.4f} status={info.get('status', '?')} iters={info.get('iter', '?')} time={dt:.1f}s ncontact_stages={(dist.min(1) < 0.005).sum()} mindist={dist.min():.4f} maxF={np.abs(cfs).max():.3f} resid={np.abs(cfs - fcs).max():.4f} max_v={np.abs(xs[:, nq:]).max():.2f}", flush=True)
