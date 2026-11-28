"""2D kinematic toy: does a smoothed force-closure metric flow to a straddle (pinch) from far starts?
State z = (wx, wz, jl, jr): pads at (wx - jl, wz), (wx + jr, wz), independent jaws. Cube 5 cm on a table.
Potentials (all + the same penetration penalty): centroid reach, per-pad sum reach, soft closure (soft eps-metric).
Plain gradient flow (Adam), no dynamics. Suggestive only.
"""
import os, sys
os.environ.setdefault('JAX_PLATFORMS', 'cpu')
import numpy as np, jax, jax.numpy as jp
jax.config.update('jax_enable_x64', True)

S = 0.025; C = jp.array([0.0, S]); RP = 0.005; MU = 1.2; JMIN, JMAX = 0.005, 0.045


def box_sdf(p):
  q = jp.abs(p - C) - S
  return jp.sqrt(jp.sum(jp.maximum(q, 0.0) ** 2) + 1e-12) + jp.minimum(jp.max(q), 0.0)


dbox = jax.grad(box_sdf)


def pads(z):
  return jp.stack([jp.array([z[0] - z[2], z[1]]), jp.array([z[0] + z[3], z[1]])])


def penalty(z):
  P = pads(z)
  d = jax.vmap(box_sdf)(P) - RP
  tab = P[:, 1] - RP
  return 1e4 * (jp.sum(jp.minimum(d, 0.0) ** 2) + jp.sum(jp.minimum(tab, 0.0) ** 2))


# fixed directions on the unit sphere of the planar wrench space (fx, fz, tau / S)
def _dirs(n=40):
  i = np.arange(n) + 0.5
  ph = np.arccos(1 - 2 * i / n); th = np.pi * (1 + 5 ** 0.5) * i
  return np.stack([np.cos(th) * np.sin(ph), np.sin(th) * np.sin(ph), np.cos(ph)], 1)
U = jp.asarray(_dirs())


def closure(z, ell, beta, tc=0.1, ts=0.05, dirs=U):
  """soft eps-metric: softmin over wrench directions of the activation-weighted soft support of the friction cones."""
  P = pads(z)
  def one(p):
    d = jp.maximum(box_sdf(p) - RP, 0.0)
    g = dbox(p)
    ng = -g                                           # push direction on the object, true geometry
    nc = (C - p) / jp.linalg.norm(C - p)              # blob geometry (object = its COM)
    n = (1 - beta) * ng + beta * nc; n = n / jp.linalg.norm(n)
    t = jp.array([-n[1], n[0]])
    r = (p - box_sdf(p) * g) - C                      # closest point on the object, relative to COM
    a = jp.exp(-d / ell) if KERNEL == 'exp' else ell ** 2 / (ell ** 2 + d ** 2)   # activation, 1 at contact (default heavy tail)
    E = jp.stack([n + MU * t, n - MU * t]) / jp.sqrt(1 + MU ** 2)
    W = jp.concatenate([E, (r[0] * E[:, 1] - r[1] * E[:, 0])[:, None] / S], 1)   # (2 edges, 3)
    return a, W
  A, W = jax.vmap(one)(P)                             # (2,), (2, 2, 3)
  proj = jp.max(jp.einsum('kd,ied->kie', dirs, W), -1)                      # (K, 2)
  sup = jp.sum(A[None, :] * tc * jax.nn.softplus(proj / tc), 1)             # soft support h_W(u_k)
  return -ts * jax.scipy.special.logsumexp(-sup / ts) + ts * jp.log(sup.shape[0])


def f_centroid(z, ell, beta):
  P = pads(z); return 30.0 * jp.sum((jp.mean(P, 0) - C) ** 2)

def f_sum(z, ell, beta):
  P = pads(z); return 30.0 * jp.sum((P - C) ** 2)

def f_closure(z, ell, beta):
  return -closure(z, ell, beta)

UP = jp.asarray(np.array([[0.0, 1.0, 0.0]]))
def f_lift(z, ell, beta):          # task-directed variant: only the +z (lift) wrench is demanded
  return -closure(z, ell, beta, dirs=UP)

# (ell, beta) ladder; ablations: TOY_LEVELS='0.1:1,0.05:1,...' (ell:beta per level), TOY_KERNEL=exp
LEVELS = [(0.10, 1.0), (0.05, 0.7), (0.02, 0.3), (0.01, 0.0), (0.005, 0.0)]
if os.environ.get('TOY_LEVELS'):
  LEVELS = [tuple(float(v) for v in lv.split(':')) for lv in os.environ['TOY_LEVELS'].split(',')]
KERNEL = os.environ.get('TOY_KERNEL', 'rat')


def descend(f, z0, iters=3000, lr=5e-4):
  tot = lambda z, ell, beta: f(z, ell, beta) + penalty(z)
  g = jax.jit(jax.grad(tot))
  z = np.array(z0, float); traj = [z.copy()]
  for ell, beta in LEVELS:
    m = np.zeros(4); v = np.zeros(4)
    for k in range(1, iters + 1):
      gr = np.asarray(g(jp.asarray(z), ell, beta))
      m = 0.9 * m + 0.1 * gr; v = 0.999 * v + 0.001 * gr ** 2
      z = z - lr * (m / (1 - 0.9 ** k)) / (np.sqrt(v / (1 - 0.999 ** k)) + 1e-12)
      z[2:] = np.clip(z[2:], JMIN, JMAX)
    traj.append(z.copy())
  return z, traj


def straddle(z):
  P = np.asarray(pads(jp.asarray(z))); d = [float(box_sdf(jp.asarray(p))) - RP for p in P]
  ok = P[0, 0] < -S and P[1, 0] > S and 0 < P[0, 1] < 2 * S and max(d) < 0.01
  return ok, P, d


if __name__ == '__main__':
  starts = [(x, 0.175, 0.04, 0.04) for x in np.linspace(-0.14, 0.14, 8)]          # above, both jaws open
  starts += [(x, 0.175, 0.04, 0.01) for x in (-0.14, -0.06, 0.06, 0.14)]           # above, one jaw nearly closed
  starts += [(x, 0.03, 0.04, 0.04) for x in (-0.12, -0.08, 0.08, 0.12)]            # beside the cube at table height
  which = sys.argv[1:] or ['centroid', 'sum', 'closure', 'lift']
  for name in which:
    f = dict(centroid=f_centroid, sum=f_sum, closure=f_closure, lift=f_lift)[name]
    n_ok = 0
    print(f'== {name}')
    for z0 in starts:
      z, traj = descend(f, z0)
      ok, P, d = straddle(z); n_ok += ok
      print(f'  start wx {z0[0]:+.2f} wz {z0[1]:.3f} jl {z0[2]:.2f} jr {z0[3]:.2f} -> '
            f'padL ({P[0,0]:+.3f},{P[0,1]:.3f}) padR ({P[1,0]:+.3f},{P[1,1]:.3f}) gaps {d[0]*1e3:5.1f}/{d[1]*1e3:5.1f} mm  '
            f'{"STRADDLE" if ok else "no"}', flush=True)
    print(f'  {name}: {n_ok}/{len(starts)} straddle', flush=True)
