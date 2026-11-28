"""Stage 1 (HANDOFF_closure.md): kinematic landscape of the closure term on the real model.

Objects frozen at their start pose; variables = the robot's actuated joints (qpos); minimize
  l_clos(q) + 1e4 sum_pairs min(dist, 0)^2  (robot-object pairs of the contact list, MJX distances)
with Adam over a ladder of (ell, g) levels; joints clipped to their ranges.  No dynamics.
End detector (as plan_check, 5 mm): two robot geoms within 5 mm of the object with opposed push normals (dot < -0.5).

usage: python closure_kin.py <Task> <a:b> <out.jsonl> [--starts real|toy] [--tier A0] [--dirs force] [--ndir 26]
         [--levels 0.1:0,0.05:0,0.02:0,0.01:0] [--iters 3000] [--lr 5e-4] [--label L]
"""
import os, sys, json, time
os.environ.setdefault('JAX_PLATFORMS', 'cpu')
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(HERE, '..', '..', 'handoff_2026-11-23_bench', 'scripts'))
import numpy as np, jax, jax.numpy as jp
jax.config.update('jax_enable_x64', True)
import mujoco
import closure as CL
import plan_check as PC
import bench_tasks as T
from mujodico import mjx


def opt(name, default, typ=float):
  a = sys.argv
  return typ(a[a.index(name) + 1]) if name in a else default


def straddle(m, x, o, thr=0.005):
  d = mujoco.MjData(m); d.qpos[:] = x[:m.nq]; mujoco.mj_kinematics(m, d)
  gp = PC._gaps(m, d, o['geoms'], o['obj_geoms'])
  near = [g[1] for g in gp if g[0] < thr]
  ok = any(np.dot(near[i], near[j]) < -0.5 for i in range(len(near)) for j in range(i + 1, len(near)))
  return bool(ok), [round(float(g[0]) * 1e3, 1) for g in gp]


def build(task, C):
  m = task.model
  act_j = sorted({int(m.actuator_trnid[a, 0]) for a in range(m.nu)})
  qa = np.array([m.jnt_qposadr[j] for j in act_j]); lo = m.jnt_range[act_j, 0]; hi = m.jnt_range[act_j, 1]
  lim = m.jnt_limited[act_j].astype(bool)
  lo = np.where(lim, lo, -np.inf); hi = np.where(lim, hi, np.inf)
  rg = set(g for o in C.O for g in o['geoms'])
  d0 = mjx.make_data(C.mm, impl='jax')
  dd = jax.jit(mjx.fwd_position)(C.mm, d0)
  pairs = np.asarray(dd._impl.contact.geom)
  pr = jp.asarray([k for k, (a, b) in enumerate(pairs) if int(a) in rg or int(b) in rg], int)
  x0 = jp.asarray(task.x_0); qaj = jp.asarray(qa)
  nq = m.nq

  def xof(qv):
    return x0.at[qaj].set(qv)

  def pen(qv):
    d = mjx.fwd_position(C.mm, d0.replace(qpos=xof(qv)[:nq]))
    dist = d._impl.contact.dist[pr]
    return 1e4 * jp.sum(jp.minimum(dist, 0.0) ** 2)

  def f(qv, ell, g):
    return C.cost(xof(qv), 1.0, ell, g) + pen(qv)
  return jax.jit(jax.value_and_grad(f)), qa, lo, hi, xof


def descend(vg, q0, levels, iters, lr, lo, hi):
  z = np.array(q0, float); hist = []
  for ell, g in levels:
    mo = np.zeros_like(z); v = np.zeros_like(z)
    for k in range(1, iters + 1):
      val, gr = vg(jp.asarray(z), ell, g); gr = np.asarray(gr)
      mo = 0.9 * mo + 0.1 * gr; v = 0.999 * v + 0.001 * gr ** 2
      z = z - lr * (mo / (1 - 0.9 ** k)) / (np.sqrt(v / (1 - 0.999 ** k)) + 1e-12)
      z = np.clip(z, lo, hi)
    hist.append(round(float(val), 4))
  return z, hist


def main():
  name = sys.argv[1]; a, b = (int(v) for v in sys.argv[2].split(':')); out = sys.argv[3]
  starts = opt('--starts', 'real', str); tier = opt('--tier', 'A0', str); dirs = opt('--dirs', 'force', str)
  ndir = opt('--ndir', 26, int); iters = opt('--iters', 3000, int); lr = opt('--lr', 5e-4)
  levels = [tuple(float(v) for v in lv.split(':')) for lv in opt('--levels', '0.1:0,0.05:0,0.02:0,0.01:0', str).split(',')]
  label = opt('--label', f'{tier}_{dirs}{ndir}', str)
  rows = []
  for seed in range(a, b):
    t = T.TASKS[name](seed); m = t.model
    C = CL.Closure(t, tier=tier, dirs=dirs, ndir=ndir, softmin=opt('--softmin', 'mean', str))
    vg, qa, lo, hi, xof = build(t, C)
    o = C.O[0]
    sfin = jax.jit(lambda x: C.scores(x, 0.01)[0])
    jn = [m.joint(j).name for j in range(m.njnt)]
    q_init = np.asarray(t.x_0)[qa]
    if starts == 'real':
      S0 = [('real', q_init)]
    else:   # 16 toy-like starts: offsets along the jaw axis (world y), wrist yaw 0
      c = np.asarray(t.x_0)[m.jnt_qposadr[m.joint(o['name']).id]:][:3] if o['name'] in jn else np.asarray(t.x_0)[:3]
      names = [jn[j] for j in sorted({int(m.actuator_trnid[k, 0]) for k in range(m.nu)})]
      def mk(dy, pz, jneg, jpos):
        q = q_init.copy()
        q[names.index('wx')] = c[0]; q[names.index('wy')] = c[1] + dy; q[names.index('wz')] = pz + 0.035
        q[names.index('jr')] = jneg; q[names.index('jl')] = jpos   # toy (x - jl, x + jr): -y pad = jr, +y pad = jl
        return q
      S0 = [(f'above{dy:+.2f}', mk(dy, 0.175, 0.04, 0.04)) for dy in np.linspace(-0.14, 0.14, 8)]
      S0 += [(f'above1j{dy:+.2f}', mk(dy, 0.175, 0.04, 0.01)) for dy in (-0.14, -0.06, 0.06, 0.14)]
      S0 += [(f'side{dy:+.2f}', mk(dy, 0.03, 0.04, 0.04)) for dy in (-0.12, -0.08, 0.08, 0.12)]
    for sname, q0 in S0:
      tic = time.time()
      z, hist = descend(vg, q0, levels, iters, lr, lo, hi)
      x = np.asarray(xof(jp.asarray(z)))
      ok, gaps = straddle(m, x, o)
      s_end = float(np.asarray(sfin(jp.asarray(x)))[0])
      x0s = np.asarray(xof(jp.asarray(q0)))
      ok0, gaps0 = straddle(m, x0s, o)
      row = dict(task=name, seed=seed, label=label, start=sname, tier=tier, dirs=dirs, ndir=ndir, levels=levels, straddle=ok,
                 gaps_mm=gaps, gaps0_mm=gaps0, s_end=round(s_end, 3), s_start=round(float(np.asarray(sfin(jp.asarray(x0s)))[0]), 3),
                 J_levels=hist, q_end=np.round(z, 4).tolist(), t=round(time.time() - tic, 1))
      rows.append(row)
      print(json.dumps(row), flush=True)
      with open(out, 'a') as fh:
        fh.write(json.dumps(row) + '\n')
  n = sum(r['straddle'] for r in rows)
  print(f'{name} {label} starts={starts}: straddle {n}/{len(rows)}', flush=True)


if __name__ == '__main__':
  main()
