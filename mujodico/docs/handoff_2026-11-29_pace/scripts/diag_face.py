"""Why do block placements stall at the face?  (2026-11-30 pm, pace session, item 0)
usage (repo root): diag_face.py <plans dir> <label> <Task> <seeds,comma>
Per stored plan, true law (CPU):
  * outcome: cube-only held metric, first gripped step, max cube-bottom height over the block top, end distance over the edge;
  * face forces over the gripped period (MuJoCo C readout at each true-law state with the plan's ctrl): A-B normal force (N), the
    tangential / (mu * normal) ratio (1 = friction saturated = sliding / jammed at the cone edge), A-pad normal force;
  * causal probes on the SAME controls:
      (a) FACE mu 0.05: the block's sliding friction -> 0.05 (priority 1) -- if the plan now clears the edge, face friction jams it;
      (b) WRIST +Dz: raise the wrist-z target by Dz from the first gripped step (10-step ramp) -- if the grasp then clears the edge,
          the plan is one smooth lift away from success (a local minimum of the planner, not a physical jam)."""
import os, sys
exec(open('mujodico/docs/handoff_2026-11-29_pace/scripts/carry_probe.py').read().split('D, lab, task, seeds')[0])
import simtools
D, lab, task, seeds = sys.argv[1:5]
for s in map(int, seeds.split(',')):
  t = T.TASKS[task](s); m = t.model; us = np.load(os.path.join(D, f'{lab}_{task}_{s}.npz'))['us']; N = us.shape[0]
  off = np.asarray(getattr(t, 'u_offset', np.zeros(m.nu)), float)
  Qm, g = np.asarray(t.metric_Q), np.asarray(t.x_goal); met = lambda x: float(util.state_cost(Qm, g, x, t.quaternion_w_idxs))
  K = 10; hm = lambda X: max(met(x) for x in X[-K - 1:])
  a, b = T._qpos_adr(m, 'cubeA'), T._qpos_adr(m, 'cubeB')
  gB = m.geom('cubeB').id; half = m.geom_size[gB][0]; top = None
  Ag = [i for i in range(m.ngeom) if m.body(m.geom_bodyid[i]).name == 'cubeA']
  pads = [m.geom(n).id for n in ('pad0', 'pad1', 'padr0', 'padr1')]
  L = [m.geom(n).id for n in ('pad0', 'pad1')]; R = [m.geom(n).id for n in ('padr0', 'padr1')]
  dd = mujoco.MjData(m); ft = np.zeros(6); f6 = np.zeros(6)
  def held(x):
    dd.qpos[:] = x[:m.nq]; mujoco.mj_kinematics(m, dd)
    gl = min(mujoco.mj_geomDistance(m, dd, i, j, 0.2, ft) for i in L for j in Ag)
    gr = min(mujoco.mj_geomDistance(m, dd, i, j, 0.2, ft) for i in R for j in Ag)
    return gl < 0.003 and gr < 0.003
  def forces(x, u):
    dd.qpos[:] = x[:m.nq]; dd.qvel[:] = x[m.nq:m.nq + m.nv]; dd.ctrl[:] = u + off; mujoco.mj_forward(m, dd)
    fn_ab = ft_ab = fn_pad = 0.0; sat = 0.0
    for c in range(dd.ncon):
      con = dd.contact[c]; g1, g2 = con.geom1, con.geom2
      mujoco.mj_contactForce(m, dd, c, f6)
      if {g1, g2} & {gB} and ({g1, g2} & set(Ag)):
        fn = f6[0]; tn = float(np.hypot(f6[1], f6[2])); fn_ab += fn; ft_ab += tn
        if fn > 1e-3: sat = max(sat, tn / (con.friction[0] * fn))
      elif ({g1, g2} & set(pads)) and ({g1, g2} & set(Ag)):
        fn_pad += f6[0]
    return fn_ab, ft_ab, sat, fn_pad
  def summary(X):
    H = np.array([held(x) for x in X]); k0 = int(np.argmax(H)) if H.any() else None
    bt = X[0, b + 2] + m.geom_size[gB][2]
    Abot = X[:, a + 2] - 0.025 - bt
    over = 1e3 * (half - np.max(np.abs(X[-1, a:a + 2] - X[0, b:b + 2])))
    return H, k0, 1e3 * Abot.max(), over
  X = np.asarray(simtools.sim_true(t, us)); H, k0, abmax, over = summary(X)
  print(f'== {lab} s{s}: held-metric {hm(X):.4f} | gripped steps {H.sum()} first {k0} | max A-bottom over block top {abmax:+.0f} mm | '
        f'end A-centre over the edge {over:+.0f} mm', flush=True)
  if k0 is not None:
    rows = []
    for k in range(k0, N, max(1, (N - k0) // 8)):
      fn, tn, sat, fp = forces(X[k], us[k])
      rows.append(f'k{k}: AB n {fn:5.1f} t {tn:4.1f} sat {sat:4.2f} | pad n {fp:5.1f} | Az {1e3 * X[k, a + 2]:4.0f}')
    print('   ' + '\n   '.join(rows), flush=True)
  # (a) slippery face, same controls
  t2 = T.TASKS[task](s); t2.model.geom_friction[gB, 0] = 0.05; t2.model.geom_priority[gB] = 1
  simtools._TRUE.clear(); X2 = np.asarray(simtools.sim_true(t2, us)); simtools._TRUE.clear()
  _, _, ab2, ov2 = summary(X2)
  print(f'   (a) FACE mu 0.05: held-metric {hm(X2):.4f} | max A-bottom over top {ab2:+.0f} mm | end over edge {ov2:+.0f} mm', flush=True)
  # (b) raise the wrist from the first gripped step
  if k0 is not None:
    res = []
    for Dz in (0.02, 0.04, 0.06):
      u2 = us.copy(); u2[:, 2] += Dz * np.clip((np.arange(N) - k0) / 10.0, 0, 1)
      X3 = np.asarray(simtools.sim_true(t, u2)); H3, _, ab3, ov3 = summary(X3)
      res.append(f'+{int(Dz * 1e3)}mm: held-metric {hm(X3):.3f} A-bottom {ab3:+.0f} mm over-edge {ov3:+.0f} mm gripped {H3.sum()}')
    print('   (b) WRIST ' + ' | '.join(res), flush=True)
