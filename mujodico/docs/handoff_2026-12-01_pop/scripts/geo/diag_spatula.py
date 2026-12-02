"""Spatula dt vs dt/2 (fix 3): same controls rolled at dt 0.02 and at dt/2 (fine_alg: dt/2, contact time constant floored at
2 x base dt); per 0.1 s: tool height, per-tip signed distance to the handle, total tip-tool normal force, knob-table force."""
import os, sys
P = 'mujodico/docs/handoff_2026-12-01_pop'; sys.path[:0] = [P + '/scripts/geo', P + '/scripts']
import xfer_tool as XT  # noqa: sets paths
import numpy as np, mujoco
import tgate_patch, truestep_patch; tgate_patch.enable(0.5e-3, 'true'); truestep_patch.enable()
import bench_tasks as T, tool_tasks, clean_tasks, geo_tasks, handik as HK  # noqa
from simtools import sim_true, metric
np.set_printoptions(precision=4, suppress=True, linewidth=220)
s = int(sys.argv[1]) if len(sys.argv) > 1 else 1; name = 'AllegroSpatulaFlipLift20'
us = np.load(P + f'/results/geo/gifus/GIFSP20_{name}_{s}.npz')['us']
if name + 'F2T' not in T.TASKS: XT.fine_alg(name, 2)
tc, tf = T.TASKS[name](s), T.TASKS[name + 'F2T'](s)
for lab, t, u, n in (('dt', tc, us, 1), ('dt/2', tf, np.repeat(us, 2, 0), 2)):
    m = t.model; d = mujoco.MjData(m); Xs = np.asarray(sim_true(t, u)); a = T._qpos_adr(m, 'spatula'); ob = m.body('spatula').id
    tips = {f: HK.tip_geom(m, f) for f in ('ff', 'mf', 'rf', 'th')}; hg = m.geom('sp_handle').id; kn = m.geom('sp_knob').id
    print(f'== {lab}: dt {m.opt.timestep}  final metric {metric(tc, Xs[-1]):.4f}  handle solref {m.geom_solref[hg]}  tip solref {m.geom_solref[tips["ff"]]}  opt.o_solref {m.opt.o_solref}')
    for k in range(0, len(Xs), int(round(0.1 / m.opt.timestep))):
        d.qpos[:] = Xs[k, :m.nq]; d.qvel[:] = Xs[k, m.nq:]; mujoco.mj_forward(m, d)
        dist = {f: round(1e3 * mujoco.mj_geomDistance(m, d, g, hg, 0.05, None), 1) for f, g in tips.items()}
        fT = fK = 0.0; f6 = np.zeros(6)
        for c in range(d.ncon):
            con = d.contact[c]; g1, g2 = con.geom1, con.geom2
            mujoco.mj_contactForce(m, d, c, f6)
            if {g1, g2} & set(tips.values()) and (m.geom_bodyid[g1] == ob or m.geom_bodyid[g2] == ob): fT += f6[0]
            if kn in (g1, g2): fK += f6[0]
        print(f'  t {k * m.opt.timestep:4.1f}  z {1e3 * (Xs[k, a + 2] - tc.x_0[a + 2]):6.1f} mm  tip-handle mm {dist}  tip N {fT:6.2f}  knob N {fK:5.2f}')
