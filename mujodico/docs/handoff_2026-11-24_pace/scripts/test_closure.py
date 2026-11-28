"""E0.3 unit tests for closure.py (+ the E0.1 detector on the witnesses).

(a) planar restriction: the 3D cone support restricted to in-plane directions equals the toy's two-edge planar
    support (closure_toy.closure, force rows), and the toy's planar closure value is reproduced for pads in a plane.
(b) along the GripperCubeLift witness (seeds 0-2) the score rises above 0.7 at the grasp and stays there while carrying;
    plan_check reports the witness as held + carried, valid.
(c) gradient and Hessian of the cost finite at 1000 random states (pads near, touching, inside the object).
(d) timing of value+grad+Hessian per knot: closure term vs the unpatched stage cost.
usage: python test_closure.py [a|b|c|d ...]
"""
import os, sys, time, json
os.environ.setdefault('JAX_PLATFORMS', 'cpu')
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(HERE, '..', '..', 'handoff_2026-11-23_bench', 'scripts'))
import numpy as np, jax, jax.numpy as jp
jax.config.update('jax_enable_x64', True)
import closure as CL
import bench_tasks as T


def test_a():
  import closure_toy as toy
  mu = 1.2
  rng = np.random.default_rng(0)
  err = 0.0
  for _ in range(200):
    th = rng.uniform(0, 2 * np.pi); n2 = np.array([np.cos(th), np.sin(th)])
    t2 = np.array([-n2[1], n2[0]])
    E = np.stack([n2 + mu * t2, n2 - mu * t2]) / np.sqrt(1 + mu ** 2)
    for _ in range(20):
      a = rng.uniform(0, 2 * np.pi); u2 = np.array([np.cos(a), np.sin(a)])
      ref = max(0.0, np.max(E @ u2)) if np.max(E @ u2) < 1 else 1.0
      # the toy's planar 2-edge support of the cone (not of the convex hull of edges): max over the cone = 1 inside
      inside = np.arccos(np.clip(u2 @ n2, -1, 1)) <= np.arctan(mu)
      ref = 1.0 if inside else np.max(E @ u2)
      got = float(CL.cone_support(jp.asarray([u2[0], 0.0, u2[1]]), jp.asarray([n2[0], 0.0, n2[1]]), mu, ta=1e-4))
      err = max(err, abs(got - ref))
  print(f'(a) in-plane cone support vs planar 2-edge cone: max abs err {err:.2e}', 'PASS' if err < 2e-3 else 'FAIL')
  # toy closure value (force-only directions) vs closure.py-style formula on the same planar pads
  U2 = np.array([[np.cos(a), np.sin(a)] for a in np.linspace(0, 2 * np.pi, 40, endpoint=False)])
  def toy_force(z, ell):
    P = np.asarray(toy.pads(jp.asarray(z)))
    tot = np.zeros(len(U2))
    for p in P:
      d = max(float(toy.box_sdf(jp.asarray(p))) - toy.RP, 0.0)
      nc = np.asarray(toy.C) - p; nc /= np.linalg.norm(nc); t = np.array([-nc[1], nc[0]])
      E = np.stack([nc + mu * t, nc - mu * t]) / np.sqrt(1 + mu ** 2)
      h = np.where(np.arccos(np.clip(U2 @ nc, -1, 1)) <= np.arctan(mu), 1.0, np.max(U2 @ E.T, 1))
      tot += ell ** 2 / (ell ** 2 + d ** 2) * 0.1 * np.log1p(np.exp(h / 0.1))
    return -0.05 * (np.log(np.mean(np.exp(-tot / 0.05))))
  def ours(z, ell):
    P = np.asarray(toy.pads(jp.asarray(z)))
    tot = np.zeros(len(U2))
    for p in P:
      d = max(float(toy.box_sdf(jp.asarray(p))) - toy.RP, 0.0)
      nc = np.asarray(toy.C) - p; nc /= np.linalg.norm(nc)
      h = np.asarray(CL.cone_support(jp.asarray(np.c_[U2[:, 0], 0 * U2[:, 0], U2[:, 1]]), jp.asarray([nc[0], 0, nc[1]]), mu, ta=1e-4))
      tot += ell ** 2 / (ell ** 2 + d ** 2) * 0.1 * np.log1p(np.exp(h / 0.1))
    return -0.05 * (np.log(np.mean(np.exp(-tot / 0.05))))
  e2 = 0.0
  for z in [(0.0, 0.03, 0.035, 0.035), (0.05, 0.1, 0.04, 0.02), (-0.1, 0.03, 0.04, 0.04), (0.0, 0.175, 0.04, 0.04)]:
    for ell in (0.1, 0.02):
      e2 = max(e2, abs(toy_force(z, ell) - ours(z, ell)))
  print(f'(a) planar closure value (force directions, blob normals): max abs diff {e2:.2e}', 'PASS' if e2 < 1e-3 else 'FAIL')


def test_b():
  import witnesses as W
  from simtools import sim_true
  import plan_check as PC
  ok = True
  for seed in range(3):
    t = T.TASKS['GripperCubeLift'](seed)
    us = W.WITNESS['GripperCubeLift'](t)
    X = sim_true(t, us)
    C = CL.Closure(t)
    s = np.array([np.asarray(jax.jit(lambda x: C.scores(x, 0.01)[0])(jp.asarray(x)))[0] for x in X])
    r = PC.check(t, us, X)
    o = r['objects']['cubeA']
    a = C.O[0]['body']
    # grasp step = first held step; carried = from there on
    k0 = o['held_first']
    after = s[k0:] if k0 is not None else s[-1:]
    print(f'(b) seed {seed}: metric {r["true_goal"]:.4f}  s: start {s[0]:.3f} max {s.max():.3f} at grasp(k{k0}) '
          f'{s[k0] if k0 is not None else float("nan"):.3f} min after grasp {after.min():.3f} end {s[-1]:.3f} | {json.dumps(o)}')
    ok &= bool(k0 is not None and after.min() > 0.7 and o['carried'] and o['valid'])
    print('   s trace:', ' '.join(f'{v:.2f}' for v in s[::3]))
  print('(b)', 'PASS' if ok else 'FAIL')


def test_c(n=1000):
  t = T.TASKS['GripperCubeLift'](0); m = t.model
  for tier in ('A0', 'A1'):
    C = CL.Closure(t, tier=tier)
    f = lambda x, ell: C.cost(x, 1.0, ell)
    g = jax.jit(jax.grad(f)); H = jax.jit(jax.hessian(f))
    rng = np.random.default_rng(1)
    from bench_tasks import _qpos_adr
    a = _qpos_adr(m, 'cubeA'); w = _qpos_adr(m, 'wx')
    bad = 0
    for i in range(n):
      x = np.array(t.x_0, float)
      c = x[a:a + 3]
      mode = i % 4
      if mode == 0:     # random wrist anywhere
        x[w:w + 3] = c + rng.uniform(-0.15, 0.15, 3); x[w + 2] = max(x[w + 2], 0.05)
      elif mode == 1:   # pads around the cube (pre-grasp, touching, inside)
        x[w:w + 2] = c[:2] + rng.normal(0, 0.01, 2); x[w + 2] = c[2] + 0.035 + rng.normal(0, 0.01)
      elif mode == 2:   # pads exactly at the cube centre (degenerate)
        x[w:w + 3] = c + np.array([0, 0, 0.035 + 0.006 + 0.0]);
      else:
        x[w:w + 3] = c + rng.normal(0, 0.03, 3)
      x[w + 3:w + 6] = rng.uniform(-0.5, 0.5, 3) if mode != 2 else 0
      for j in ('jl', 'jr'):
        x[_qpos_adr(m, j)] = rng.uniform(0.0, 0.045) if mode != 2 else 0.0
      ell = [0.1, 0.05, 0.02, 0.01][i % 4]
      gv = np.asarray(g(jp.asarray(x), ell)); Hv = np.asarray(H(jp.asarray(x), ell))
      if not (np.isfinite(gv).all() and np.isfinite(Hv).all()):
        bad += 1
    print(f'(c) tier {tier}: {bad}/{n} states with non-finite gradient/Hessian', 'PASS' if bad == 0 else 'FAIL')


def test_d():
  from mujodico.examples.methods import transcription_lifted_multiple_shooting as TR
  from mujodico.examples.methods import util
  t = T.TASKS['GripperCubeLift'](0)
  Q, g, qi = jp.asarray(t.Q), jp.asarray(t.x_goal), t.quaternion_w_idxs
  base = lambda x: util.state_cost(Q, g, x, qi)
  for tier in ('A0', 'A1'):
    C = CL.Closure(t, tier=tier)
    clos = lambda x: C.cost(x, 1.0, 0.02)
    for nm, f in (('stage(state)', base), (f'closure {tier}', clos), (f'stage+closure {tier}', lambda x: base(x) + clos(x))):
      fn = jax.jit(jax.vmap(lambda x: (f(x), jax.grad(f)(x), jax.hessian(f)(x))))
      X = jp.tile(jp.asarray(t.x_0), (50, 1))
      jax.block_until_ready(fn(X))
      tic = time.time()
      for _ in range(20):
        jax.block_until_ready(fn(X))
      print(f'(d) {nm:22s}: {(time.time() - tic) / 20 / 50 * 1e6:8.1f} us per knot (value+grad+Hessian, vmap over 50 knots, CPU)')


if __name__ == '__main__':
  which = sys.argv[1:] or ['a', 'b', 'c', 'd']
  for w in which:
    globals()['test_' + w]()
