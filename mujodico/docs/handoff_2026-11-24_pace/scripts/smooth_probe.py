"""Gradient probe for configuration-space (correlated) smoothing of the contact law (2026-11-24, PACE session).

Model: each step, K copies of the state with the ROBOT displaced by a shared random delta_k (wrist pose + jaws, the servo
targets shifted by the same delta so each copy starts in equilibrium) are stepped with the smoothed MJX law; the OBJECTS'
next state is the average over the copies, the robot's next state is the unperturbed one.  delta_k ~ N(0, rho^2 diag(s)),
fixed for the whole probe (common random numbers); rho = 0 is the current law.
Objective: the task's single-shooting cost (sum stage + terminal), untouched.  Gradient w.r.t. all controls.

usage: python smooth_probe.py <Task> <seed> [--K 64] [--rhos 0,0.02,0.05,0.1] [--sigs 1,10] [--inits far,mid,near]
"""
import os, sys, json, time
os.environ.setdefault('JAX_PLATFORMS', 'cpu')
HERE = os.path.dirname(os.path.abspath(__file__))
BENCH = os.path.join(HERE, '..', '..', 'handoff_2026-11-23_bench', 'scripts')
SC = os.path.join(HERE, '..', '..', 'handoff_2026-11-22', 'scripts')
sys.path.insert(0, HERE); sys.path.insert(0, BENCH); sys.path.insert(0, SC)
import numpy as np, jax, jax.numpy as jp, mujoco
jax.config.update('jax_enable_x64', True)
import bench_tasks as T
from reloc_lms import LMS_KW
from ilqr import opt
from mujodico import mjx
from mujodico.examples.methods import IppasLiftedMultipleShooting, util
from simtools import sim_true, metric
import witnesses as W
from make_inits import grip_close_step, held


def build(task, K, seed=0, mix=1.0):
  m = task.model; nq, nv, nu = m.nq, m.nv, task.nu
  lms = IppasLiftedMultipleShooting(task, **dict(LMS_KW)); base = lms.transcription.contact_smoothing
  mm = mjx.put_model(m, impl='jax', contact_approximation=task.contact_approx, contact_smoothing=task.contact_smoothing)
  dmake = mjx.make_data(mm, impl='jax'); ffm = float(LMS_KW['far_field_margin'])
  # robot joints driven by position actuators (wrist + jaws): perturb qpos and the matching ctrl by the same delta
  aj = [(a, int(m.actuator_trnid[a, 0])) for a in range(nu)]
  qadr = np.array([int(m.jnt_qposadr[j]) for _, j in aj]); aidx = np.array([a for a, _ in aj])
  rot = np.array([m.joint(j).name in ('wrx', 'wry', 'wrz') for _, j in aj])
  scale = np.where(rot, 2.0, 1.0)              # rad per m of rho for wrist rotations (rho 5 cm -> 0.1 rad)
  free_dofs = []; free_q = []
  for j in range(m.njnt):
    if m.jnt_type[j] == mujoco.mjtJoint.mjJNT_FREE:
      free_q += list(range(m.jnt_qposadr[j], m.jnt_qposadr[j] + 7)); free_dofs += list(range(m.jnt_dofadr[j], m.jnt_dofadr[j] + 6))
  obj_x = np.array(free_q + [nq + d for d in free_dofs], int)
  Z = np.random.default_rng(seed).standard_normal((K, len(aj))) * scale
  Q, Qf, R, g, ur = map(jp.asarray, (task.Q, task.Qf, task.R, task.x_goal, task.u_ref)); qi = task.quaternion_w_idxs
  x0 = jp.asarray(task.x_0); lb, ub = (jp.asarray(b) for b in task.u_bounds)
  qadr_j, aidx_j, obj_j, Zj = jp.asarray(qadr), jp.asarray(aidx), jp.asarray(obj_x), jp.asarray(Z)

  def step(x, u, eps, rho):
    me = mm.replace(opt=mm.opt.replace(_impl=mm.opt._impl.replace(contact_smoothing=eps, contact_far_field_margin=ffm)))
    def one(z):
      dq = rho * z
      d = dmake.replace(qpos=x[:nq].at[qadr_j].add(dq), qvel=x[nq:nq + nv], ctrl=jp.clip(u.at[aidx_j].add(dq), lb, ub))
      d2 = mjx.step(me, d)
      return jp.concatenate([d2.qpos, d2.qvel, d2.act])
    x0n = one(jp.zeros(len(aj)))
    xs = jax.vmap(one)(Zj)
    # mix: weight of the displaced copies' mean; 1 - mix = weight of the actual (undisplaced) robot's contact result,
    # so the real gripper's contacts always count (mix 1: the plan can sweep the real gripper through the object)
    xo = (1.0 - mix) * x0n[obj_j] + mix * jp.mean(xs[:, obj_j], 0)
    xn = x0n.at[obj_j].set(xo)
    # renormalise averaged free-joint quaternions
    for k in range(0, len(free_q), 7):
      qa = free_q[k] + 3
      xn = xn.at[qa:qa + 4].set(xn[qa:qa + 4] / jp.linalg.norm(xn[qa:qa + 4]))
    return xn

  def J(U, eps, rho):
    def st(x, u):
      xn = step(x, u, eps, rho)
      return xn, util.state_cost(Q, g, x, qi) + util.control_cost(R, ur, u)
    xN, c = jax.lax.scan(st, x0, U)
    return jp.sum(c) + util.state_cost(Qf, g, xN, qi), xN
  vg = jax.jit(jax.value_and_grad(lambda U, e, r: J(U, e, r)[0]))
  roll = jax.jit(lambda U, e, r: J(U, e, r)[1])
  names = [m.actuator(a).name for a in range(nu)]
  return vg, roll, base, names


def main():
  name = sys.argv[1]; seed = int(sys.argv[2])
  K = opt('--K', 64, int)
  rhos = [float(v) for v in opt('--rhos', '0,0.02,0.05,0.1', str).split(',')]
  sigs = [float(v) for v in opt('--sigs', '1,10', str).split(',')]
  inits = opt('--inits', 'far,mid,near', str).split(',')
  t = T.TASKS[name](seed); m = t.model
  w = np.asarray(W.WITNESS[name](t) if name in W.WITNESS else t.witness(), float); kc = grip_close_step(t, w)
  U0 = {'far': np.zeros((t.horizon, t.nu)), 'mid': held(w, max(1, kc // 2)), 'near': held(w, kc)}
  vg, roll, base, names = build(t, K)
  a = m.joint('cubeA').qposadr[0] if 'cubeA' in [m.joint(i).name for i in range(m.njnt)] else None
  wq = [m.joint(j).qposadr[0] for j in ('wx', 'wy', 'wz')]
  for ini in inits:
    U = jp.asarray(U0[ini])
    X = sim_true(t, np.asarray(U)); xs = X[min(t.horizon, kc if ini != 'far' else 0)]
    wrist = xs[wq]; cube = X[0, a:a + 3] if a is not None else None
    to_cube = (cube[:2] - wrist[:2]); to_cube /= max(np.linalg.norm(to_cube), 1e-9)
    print(f'== init {ini}: true metric {metric(t, X[-1]):.4f}  wrist (held) {np.round(wrist, 3)}  cube {np.round(cube, 3)}', flush=True)
    for s in sigs:
      for rho in rhos:
        tic = time.time()
        Jv, G = vg(U, jp.asarray(base * s), jp.asarray(rho)); Jv = float(Jv); G = np.asarray(G)
        d = -G.sum(0)                                     # descent direction, summed over time (per actuator)
        dn = d / max(np.linalg.norm(d), 1e-30)
        ix = {n: i for i, n in enumerate(names)}
        dxy = np.array([dn[ix['a_wx']], dn[ix['a_wy']]])
        cos_xy = float(dxy @ to_cube / max(np.linalg.norm(dxy), 1e-30))
        grip = [round(float(dn[ix[n]]), 3) for n in names if 'grip' in n]
        # short line search along -G (normalised by its max entry)
        step_dir = -G / max(np.abs(G).max(), 1e-30)
        ls = {}
        for al in (0.01, 0.03, 0.1):
          Jl, _ = vg(U + al * step_dir, jp.asarray(base * s), jp.asarray(rho))
          ls[al] = round(float(Jl) - Jv, 4)
        print(f'  sig {s:g} rho {rho:.2f}: J {Jv:9.4f} |g|/J {np.linalg.norm(G) / max(abs(Jv), 1e-12):.2e}  descent: '
              f'xy->cube cos {cos_xy:+.2f} |xy| {np.linalg.norm(dxy):.2f}  z {dn[ix["a_wz"]]:+.2f}  grip {grip}  '
              f'dJ(line 0.01/0.03/0.1) {ls}  ({time.time() - tic:.0f}s)', flush=True)


if __name__ == '__main__':
  main()
