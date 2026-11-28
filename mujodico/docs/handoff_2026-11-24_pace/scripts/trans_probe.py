"""E4.1 probe (no optimization): transmission T_o on states of the CubeLift / CubeStack witnesses (hold, pre-grasp,
mid-close, grasped, lifted) plus a one-sided push (grasped state with the -y jaw opened) and a top press (pads on the
top face).  For k in {1, 2, 3}: singular values of T_o, m_o, d m_o / d u (grip components), and the task stage-cost
gradient for comparison; line scan of m_o along the witness closing segment.
usage: python trans_probe.py <Task> <seed> <out.jsonl> [--sig 1] [--ffm 0.01]"""
import os, sys, json, time
os.environ.setdefault('JAX_PLATFORMS', 'cpu')
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import numpy as np, jax, jax.numpy as jp
jax.config.update('jax_enable_x64', True)
import closure as CL, trans as TR, plan_check as PC
import bench_tasks as T, witnesses as W
from simtools import sim_true
from mujodico.examples.methods import util


def main():
  name, seed, out = sys.argv[1], int(sys.argv[2]), sys.argv[3]
  a = sys.argv
  sig = float(a[a.index('--sig') + 1]) if '--sig' in a else 1.0
  ffm = float(a[a.index('--ffm') + 1]) if '--ffm' in a else None
  t = T.TASKS[name](seed); m = t.model; C = CL.Closure(t)
  us = W.WITNESS[name](t); X = sim_true(t, us)
  chk = PC.check(t, us, X); o = list(chk['objects'].values())[0]
  kg = o['held_first']                      # first held step
  names = [m.actuator(i).name for i in range(m.nu)]
  ig = [names.index(n) for n in names if n.startswith('a_grip')]; iz = names.index('a_wz')
  jl, jr = (m.jnt_qposadr[m.joint(j).id] for j in ('jl', 'jr'))
  wq = m.jnt_qposadr[m.joint('wz').id]
  # pre-grasp = last step before the jaws start closing (jaw opening falls below 95% of its start)
  kpre = int(np.argmax(X[:, jl] < 0.95 * X[0, jl])) - 1
  a0 = m.jnt_qposadr[m.joint(C.O[0]['name']).id]
  klift = int(np.argmax(X[:, a0 + 2] > X[0, a0 + 2] + 0.03))
  states = dict(hold=0, pregrasp=kpre, midclose=(kpre + kg) // 2, grasped=kg + 1, lifted=klift)
  S = {n: (X[k].copy(), us[min(k, len(us) - 1)].copy()) for n, k in states.items()}
  x1, u1 = S['grasped'][0].copy(), S['grasped'][1].copy()
  x1[jr] = 0.04; u1[names.index('a_grip_r')] = 0.04 - t.u_offset[names.index('a_grip_r')] if 'a_grip_r' in names else u1[ig[-1]]
  S['onesided'] = (x1, u1)
  x2, u2 = S['grasped'][0].copy(), S['grasped'][1].copy()
  c = X[kg, a0:a0 + 3]
  x2[m.jnt_qposadr[m.joint('wx').id]] = c[0]; x2[m.jnt_qposadr[m.joint('wy').id]] = c[1]
  x2[wq] = c[2] + 0.025 + 0.045 + 0.006 - 1e-4; x2[jl] = x2[jr] = 0.01
  S['toppress'] = (x2, u2)
  f, base, lms = TR.make_step(t, ffm)
  eps = jp.asarray(base * sig)
  Q, g, qi = jp.asarray(t.Q), jp.asarray(t.x_goal), t.quaternion_w_idxs
  for k in (1, 2, 3):
    Tf = TR.make_T(t, C, f, k)
    def mo(x, u):
      return TR.softmin_sv(Tf(x, u, eps)[0])[0]
    mg = jax.jit(lambda x, u: (mo(x, u), jax.jacfwd(mo, argnums=1)(x, u)))   # forward-over-forward (solver while_loop)
    Tj = jax.jit(lambda x, u: Tf(x, u, eps))
    def task_k(x, u):
      z = x
      for _ in range(k):
        z = f(z, u, eps)
      return util.state_cost(Q, g, z, qi)
    tg = jax.jit(jax.jacfwd(task_k, argnums=1))
    res = {}
    for n, (x, u) in S.items():
      tic = time.time()
      To = np.asarray(Tj(jp.asarray(x), jp.asarray(u)))[0]
      sv = np.linalg.svd(To, compute_uv=False)
      v, gr = mg(jp.asarray(x), jp.asarray(u)); gr = np.asarray(gr); tgr = np.asarray(tg(jp.asarray(x), jp.asarray(u)))
      res[n] = dict(m=float(v), sv=np.round(sv, 5).tolist(), dm_dgrip=np.round(gr[ig], 5).tolist(), dm_dwz=round(float(gr[iz]), 5),
                    dm_norm=round(float(np.linalg.norm(gr)), 5), task_g_grip=np.round(tgr[ig], 5).tolist(), task_g_wz=round(float(tgr[iz]), 5),
                    task_g_norm=round(float(np.linalg.norm(tgr)), 5), t=round(time.time() - tic, 2))
    scan = [round(float(mg(jp.asarray(X[kk]), jp.asarray(us[kk]))[0]), 5) for kk in range(max(kpre - 2, 0), kg + 4)]
    rise = scan[-1] - scan[0]; jumps = float(np.max(np.abs(np.diff(scan)))) if len(scan) > 1 else 0.0
    row = dict(task=name, seed=seed, sig=sig, ffm=ffm, k=k, states=states, res=res, scan=scan, scan_rise=rise, scan_maxjump=jumps,
               ratio_grasp_onesided=res['grasped']['m'] / max(res['onesided']['m'], 1e-12),
               grip_grad_sign_at_pregrasp=float(-np.sum(res['pregrasp']['dm_dgrip'])))
    print(json.dumps(row), flush=True)
    with open(out, 'a') as fh:
      fh.write(json.dumps(row) + '\n')


if __name__ == '__main__':
  main()
