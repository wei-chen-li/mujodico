"""Iterate snapshots + solver trace for IP-PAS / LMS on any example task.
usage: diag_task.py <TaskName> <seed> <out.npz> [iters]
"""
import sys, time, json
import numpy as np, jax, jax.numpy as jp, mujoco
from mujodico import mjx
from mujodico.examples.benchmark_ippas import make_task
from mujodico.examples.methods import IppasLiftedMultipleShooting, util
from mujodico.trajopt._src.fatrop_ref import ippas
from mujodico.trajopt._src.transcriptions import _extract_contact_indices

name, seed, out = sys.argv[1], int(sys.argv[2]), sys.argv[3]
iters = int(sys.argv[4]) if len(sys.argv) > 4 else 150
task = make_task(name, seed)
method = IppasLiftedMultipleShooting(task, max_iter=iters, record_trace=True)
trans = method.transcription; nu = task.nu; nq, nv = task.model.nq, task.model.nv
f_contact = jax.jit(jax.vmap(lambda x, w: w[nu:] - trans.stage_equality(x, w)))

model = mjx.put_model(task.model, impl='jax', contact_approximation=task.contact_approx,
                      contact_smoothing=trans.contact_smoothing)
data0 = mjx.make_data(model, impl=model.impl)
cf_addr, contacts = _extract_contact_indices(model)
dpos = jax.jit(jax.vmap(lambda x: mjx.fwd_position(model, data0.replace(qpos=x[:nq], qvel=x[nq:nq+nv]))._impl.contact.dist))
geom = np.asarray(jax.jit(mjx.fwd_position)(model, data0)._impl.contact.geom)
gname = lambda g: mujoco.mj_id2name(task.model, mujoco.mjtObj.mjOBJ_GEOM, int(g)) or f'geom{int(g)}'
pairs = [f'{gname(a)}|{gname(b)}' for a, b in geom]
print('contacts:', [(i, p, c.dim, c.cf_index) for i, (p, c) in enumerate(zip(pairs, contacts))], flush=True)

# full run with trace
xs0, us0 = task.xs_init, task.us_init
ws0 = np.concatenate([us0, np.zeros((trans.N, trans.nw - nu))], axis=1)
tic = time.time()
Sfull = method.solver.solve(method._params(), xs0, ws0, max_iter=iters)
summ = ippas.IpPasSolver.summarize(Sfull)
trace = summ.get('trace', np.zeros((0, 12)))
print(f'full run: status={summ["status"]} it={summ["iterations"]} resto={summ["n_restorations"]} ({time.time()-tic:.1f}s)', flush=True)
print(ippas.IpPasSolver.format_trace(trace), flush=True)

def goal_err(xs): return float(util.state_cost(task.Q, task.x_goal, xs[-1], task.quaternion_w_idxs))
ks = [1, 2, 3, 5, 8, 12, 16, 20, 25, 30, 40, 50, 60, 80, 100, 120, 150]
ks = [k for k in ks if k <= iters]
snaps, rows = {}, []
print(f"{'k':>4} {'goal_err':>9} {'obj_state_T':>28} {'mindist':>8} {'gam_n_max':>9} {'fc_n_max':>9} {'resid':>8} {'status'}", flush=True)
for k in ks:
    traj = method.solve({'xs': xs0, 'us': us0}, iterations=k, verbose=False)
    xs, us, cfs = traj['xs'], traj['us'], traj['cfs']
    ws = np.concatenate([us, cfs], axis=1)
    fcs = np.asarray(f_contact(jp.asarray(xs[:-1]), jp.asarray(ws)))
    dist = np.asarray(dpos(jp.asarray(xs)))
    gn = np.stack([cfs[:, c.cf_index] for c in contacts], 1); fn = np.stack([fcs[:, c.cf_index] for c in contacts], 1)
    ge = goal_err(xs)
    qi = np.flatnonzero(np.diag(task.Q)[:nq] > 0)
    rows.append([k, ge, dist.min(), gn.max(), fn.max(), np.abs(cfs - fcs).max()])
    print(f"{k:4d} {ge:9.4f} {np.array2string(xs[-1, qi], precision=3):>28} {dist.min():8.4f} {gn.max():9.4f} {fn.max():9.4f} {np.abs(cfs-fcs).max():8.4f} {traj['status']}", flush=True)
    snaps.update({f'xs_{k}': xs, f'us_{k}': us, f'cfs_{k}': cfs, f'fcs_{k}': fcs, f'dist_{k}': dist})
np.savez(out, rows=np.array(rows), trace=trace, pairs=np.array(pairs), cf_index=np.array([c.cf_index for c in contacts]),
         cf_dim=np.array([c.dim for c in contacts]), x0=task.x_0, xgoal=task.x_goal, **snaps)
print('saved', out, flush=True)
