"""Replay planned controls under (a) the planning model, (b) the same law with
eps ~ 0 but the smoothed model's 2*dt lookahead, (c) the true law (eps = 0,
dt lookahead, no far-field margin). Open loop from the plan's x0.
usage: replay.py <Task> <npz glob> [out.jsonl]"""
import sys, glob, json, re, numpy as np
from mujodico.examples.benchmark_ippas import make_task
from mujodico.examples.methods import IppasLiftedMultipleShooting, util

name, pat = sys.argv[1], sys.argv[2]
out = sys.argv[3] if len(sys.argv) > 3 else None
files = sorted(glob.glob(pat), key=lambda f: int(re.findall(r'_(\d+)\.npz$', f)[0]))
plan = true = None
for f in files:
    seed = int(re.findall(r'_(\d+)\.npz$', f)[0])
    t = make_task(name, seed)
    if plan is None:
        plan = IppasLiftedMultipleShooting(t, far_field_margin=0.01)
        true = IppasLiftedMultipleShooting(t)  # legacy law, no margin
    else:
        plan.update(t); true.update(t)
    z = np.load(f)
    xs, us = z['xs'], z['us']
    ge = lambda x: float(util.state_cost(t.Q, t.x_goal, x[-1], t.quaternion_w_idxs))
    nq = t.model.nq
    row = dict(task=name, seed=seed, file=f.split('/')[-1], plan_goal=ge(xs))
    for key, m, mult in (('smooth', plan, 1.0), ('eps0_2dt', true, 1e-12), ('true', true, 0.0)):
        xr, cr = m.rollout(xs[0], us, mult)
        dq = np.abs(xr[:, :nq] - xs[:, :nq]).max(1)
        row[key + '_goal'] = ge(xr)
        row[key + '_dq'] = float(dq.max())
        row[key + '_nan'] = bool(~np.isfinite(xr).all())
        if key == 'true':
            np.savez(f.replace('.npz', '.true.npz'), xr=xr, cr=cr)
    print(json.dumps(row), flush=True)
    if out:
        with open(out, 'a') as fh: fh.write(json.dumps(row) + '\n')
