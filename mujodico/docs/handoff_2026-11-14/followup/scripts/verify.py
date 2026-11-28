import sys, glob, numpy as np
from mujodico.examples.benchmark_ippas import make_task
from mujodico.examples.methods import IppasLiftedMultipleShooting, util
d = sys.argv[1]; m = None
for lab in ('2PDR', '2PD'):
    out = []
    for seed in range(20):
        t = make_task('AllegroBallTable', seed)
        if m is None: m = IppasLiftedMultipleShooting(t, far_field_margin=0.01)
        else: m.update(t)
        z = np.load(f'{d}/{lab}_AllegroBallTable_{seed}.npz')
        xr, _ = m.rollout(z['xs'][0], z['us'])
        g = float(util.state_cost(t.Q, t.x_goal, xr[-1], t.quaternion_w_idxs))
        gp = float(util.state_cost(t.Q, t.x_goal, z['xs'][-1], t.quaternion_w_idxs))
        out.append((seed, g, gp, float(np.abs(xr - z['xs']).max()), float(np.abs(z['xs'][0]-np.asarray(t.x_0)).max())))
    print(lab, 'rollout goal<0.01:', sum(o[1] < 0.01 for o in out), '/20')
    for o in out: print('  %2d roll_goal %.4f plan_goal %.4f max|x_roll-x_plan| %.2e x0err %.1e' % o)
