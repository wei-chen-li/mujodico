import os, sys
exec(open('mujodico/docs/handoff_2026-11-29_pace/scripts/carry_probe.py').read().split('D, lab, task, seeds')[0])
for name in sys.argv[1].split(','):
  for s in (0, 1):
    t = T.TASKS[name](s); m = t.model; a, b = T._qpos_adr(m, 'cubeA'), T._qpos_adr(m, 'cubeB'); w = T._qpos_adr(m, 'wz')
    Qm, g = np.asarray(t.metric_Q), np.asarray(t.x_goal); met = lambda x: float(util.state_cost(Qm, g, x, t.quaternion_w_idxs))
    N = 30; z = np.zeros((N, m.nu))
    X = np.asarray(sim_true(t, z)); d_start = 1e3 * np.abs(X[-1, a:a + 3] - X[0, a:a + 3]).max(); dB = 1e3 * np.abs(X[-1, b:b + 3] - X[0, b:b + 3]).max()
    x1 = np.array(t.x_0); x1[a:a + 7] = g[a:a + 7]; x1[a + 2] += 0.002; X1 = np.asarray(sim_true(t, z, x0=x1)); d_goal = 1e3 * (X1[-1, a:a + 3] - g[a:a + 3])
    # wrist driven down onto the block: target wz 0 (relative offset -0.15) over 30 steps, wrist at x = -HW/2 (over the block)
    u = np.zeros((N, m.nu)); u[:, 0] = -type(t).HW / 2; u[:, 2] = -0.15; X2 = np.asarray(sim_true(t, u))
    dd = mujoco.MjData(m); dd.qpos[:] = X2[-1, :m.nq]; mujoco.mj_kinematics(m, dd)
    padz = min(dd.geom_xpos[m.geom(n).id][2] for n in ('pad0', 'pad1', 'padr0', 'padr1'))
    dd.qpos[:] = t.x_0[:m.nq]; mujoco.mj_kinematics(m, dd); padz0 = min(dd.geom_xpos[m.geom(n).id][2] for n in ('pad0', 'pad1', 'padr0', 'padr1'))
    ext = 0.025 * (abs(np.cos(2*np.arctan2(t.x_0[a+6], t.x_0[a+3]))) + abs(np.sin(2*np.arctan2(t.x_0[a+6], t.x_0[a+3]))))
    xp = np.array(t.x_0); xp[a] = ext + 0.0005; m0, mp = met(t.x_0), met(xp)
    print(f'{name:20s} s{s}: A start {np.round(t.x_0[a:a+3]*1e3,0)} goal {np.round(g[a:a+3]*1e3,0)} | rest drift A {d_start:.1f} B {dB:.1f} mm | '
          f'at goal {np.round(d_goal,1)} mm | pads start z {1e3*padz0:.0f}, pressed onto block {1e3*padz:.0f} mm (top 50) | '
          f'start {m0:.2f} push-to-face removes {100*(1-mp/m0):.0f}%', flush=True)
