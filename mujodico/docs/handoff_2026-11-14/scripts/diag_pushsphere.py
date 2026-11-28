"""Snapshot IP-PAS / lifted-multiple-shooting iterates on PushSphere2d.

For each iteration cap k, re-solve from the zero/linear init with max_iter=k
(the algorithm is deterministic, so this is iterate k of one run) and record
geometry of the pusher relative to the object, lifted vs. actual contact force.
"""
import sys, time
import numpy as np
import jax, jax.numpy as jp
from mujodico.examples.tasks import PushSphere2d
from mujodico.examples.methods import IppasLiftedMultipleShooting, util

seed = int(sys.argv[1]) if len(sys.argv) > 1 else 0
out_path = sys.argv[2] if len(sys.argv) > 2 else f'diag_seed{seed}.npz'
task = PushSphere2d(seed)
print('x0', task.x_0, 'goal', task.x_goal, flush=True)
method = IppasLiftedMultipleShooting(task)
trans = method.transcription
nu = task.nu
f_contact = jax.jit(jax.vmap(lambda x, w: w[nu:] - trans.stage_equality(x, w)))

R_SUM = 0.05 + 0.08
def geometry(xs, cfs, fcs):
    pp, po = xs[:-1, 0:2], xs[:-1, 2:4]
    d = po - pp
    dist = np.linalg.norm(d, axis=1)
    gap = dist - R_SUM
    n = d / dist[:, None]                       # push direction on object
    dg = -po / np.maximum(np.linalg.norm(po, axis=1), 1e-9)[:, None]  # object->goal
    cos = np.sum(n * dg, axis=1)
    g = cfs[:, 0]
    w = np.maximum(g, 0) + 1e-12
    return dict(gap_min=gap.min(), gap_mean=gap.mean(),
                cos_mean=cos.mean(), cos_gw=(cos * w).sum() / w.sum(),
                gam_max=g.max(), gam_min=g.min(), gam_sum=g.sum(),
                fc_max=fcs[:, 0].max(), resid=np.abs(cfs - fcs).max(),
                t_first_touch=int(np.argmax(gap < 0.0)) if (gap < 0).any() else -1,
                obj_T=xs[-1, 2:4].copy(), push_T=xs[-1, 0:2].copy())

ks = [1, 2, 3, 4, 5, 6, 8, 10, 12, 15, 20, 25, 30, 40, 50, 60, 80, 100, 150, 200]
rows, snaps = [], {}
hdr = f"{'k':>4} {'it':>4} {'goal_err':>9} {'gap_min':>8} {'gap_mean':>8} {'cos_mean':>8} {'cos_gw':>7} {'gam_max':>8} {'gam_min':>8} {'fc_max':>8} {'resid':>8} {'touch_t':>7} {'status'}"
print(hdr, flush=True)
for k in ks:
    tic = time.time()
    traj = method.solve({'xs': task.xs_init, 'us': task.us_init}, iterations=k, verbose=False)
    xs, us, cfs = traj['xs'], traj['us'], traj['cfs']
    ws = np.concatenate([us, cfs], axis=1)
    fcs = np.asarray(f_contact(jp.asarray(xs[:-1]), jp.asarray(ws)))
    ge = float(util.state_cost(task.Q, task.x_goal, xs[-1], task.quaternion_w_idxs))
    gm = geometry(xs, cfs, fcs)
    print(f"{k:4d} {traj['iterations']:4d} {ge:9.4f} {gm['gap_min']:8.4f} {gm['gap_mean']:8.4f} {gm['cos_mean']:8.3f} {gm['cos_gw']:7.3f} {gm['gam_max']:8.4f} {gm['gam_min']:8.4f} {gm['fc_max']:8.4f} {gm['resid']:8.4f} {gm['t_first_touch']:7d} {traj['status']}  ({time.time()-tic:.1f}s)", flush=True)
    snaps[f'xs_{k}'] = xs; snaps[f'cfs_{k}'] = cfs; snaps[f'fcs_{k}'] = fcs; snaps[f'us_{k}'] = us
    rows.append([k, traj['iterations'], ge, gm['gap_min'], gm['gap_mean'], gm['cos_mean'], gm['cos_gw'], gm['gam_max'], gm['gam_min'], gm['fc_max'], gm['resid'], gm['t_first_touch']])
np.savez(out_path, rows=np.array(rows), x0=task.x_0, **snaps)
print('saved', out_path, flush=True)
