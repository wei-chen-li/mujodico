"""Method B (HANDOFF_closure.md section 5): object transmission (manipulability) term.

f(x, u)    one step of the smoothed LIFTED contact law (default; reverse-mode differentiable; the cube tasks need no
           FULLLAW) or, with MAN_LAW=full, of the full law trans.true_step (forward mode only: while_loop solver)
x_k(d)     state after k steps from x with controls u + d held
T_o        d(object twist in x_k) / d d   (6 x nu; rotational rows scaled by rho_o)
m_o        soft-min singular value of T_o (generalized mean, power p = -4)
l_man      w_m sum_o omega_o (1 - m_o / (m_o + m_ref))
Gradient-only use (L-BFGS); its gradient holds second derivatives of the dynamics (the close x lift cross terms).
"""
import os, sys
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(HERE, '..', '..', 'handoff_2026-11-23_bench', 'scripts'))
sys.path.insert(0, os.path.join(HERE, '..', '..', 'handoff_2026-11-22', 'scripts'))
import numpy as np, jax, jax.numpy as jp
import mujoco


def object_dofs(task, C):
  m = task.model; out = []
  for o in C.O:
    j = [j for j in range(m.njnt) if m.jnt_bodyid[j] == o['body'] and m.jnt_type[j] == mujoco.mjtJoint.mjJNT_FREE][0]
    out.append((m.nq + int(m.jnt_dofadr[j]), o['rho']))
  return out


def make_step(task, ffm=None):
  from reloc_lms import LMS_KW
  from mujodico.examples.methods import IppasLiftedMultipleShooting
  kw = dict(LMS_KW)
  if ffm is not None:
    kw['far_field_margin'] = ffm
  lms = IppasLiftedMultipleShooting(task, **kw); tr = lms.transcription
  if os.environ.get('MAN_LAW', 'lifted') == 'full':   # all constraint forces; while_loop solver -> forward mode only
    return (lambda x, u, eps: tr.true_step(x, u, eps)[0]), tr.contact_smoothing, lms
  ncf = tr.nw - task.nu
  def f(x, u, eps):   # lifted contact law (as LFDDP / ssqn): reverse-mode differentiable
    cf = -tr.stage_equality(x, jp.concatenate([u, jp.zeros(ncf)]), None, eps)
    return tr.dynamics(x, jp.concatenate([u, cf]))
  return f, tr.contact_smoothing, lms


def make_T(task, C, f, k=2):
  dofs = object_dofs(task, C)
  def T(x, u, eps):
    def xk(dlt):
      z = x
      for _ in range(k):
        z = f(z, u + dlt, eps)
      return z
    J = jax.jacfwd(xk)(jp.zeros_like(u))          # (nx, nu)
    out = []
    for va, rho in dofs:
      Jo = J[va:va + 6]
      Jo = Jo.at[3:].multiply(rho)
      out.append(Jo)
    return jp.stack(out)                            # (nO, 6, nu)
  return T


def softmin_sv(To, p=-4.0, eps=1e-12):
  ev = jp.linalg.eigvalsh(To @ To.T)                # (6,) squared singular values
  sv = jp.sqrt(jp.maximum(ev, 0.0) + eps)
  return jp.mean(sv ** p) ** (1.0 / p), sv


def make_man(task, C, k=2, m_ref=None, ffm=None):
  """l_man(X, U, eps) summed over knots, for closure_ssqn (gradient only)."""
  f, base, _ = make_step(task, ffm)
  T = make_T(task, C, f, k)
  mref = float(os.environ.get('MAN_REF', '0.01')) if m_ref is None else m_ref
  def man(X, U, eps):
    def one(x, u):
      Ts = T(x, u, eps)
      ms = jax.vmap(lambda To: softmin_sv(To)[0])(Ts)
      return jp.sum(1.0 - ms / (ms + mref))
    return jp.sum(jax.vmap(one)(X[:-1], U))
  return man


def make_man_local(task, C, k=2, m_ref=None, ffm=None):
  """Per-knot l_man(x_k, u_k) = sum_o (1 - m_o / (m_o + m_ref)) with forward-mode local gradients (the solver's
  while_loop rules out reverse mode through T_o).  Returns jitted (X, U, eps) -> (sum, dX (N+1, nx), dU (N, nu));
  the caller maps dX through the rollout with a VJP."""
  f, base, _ = make_step(task, ffm)
  T = make_T(task, C, f, k)
  mref = float(os.environ.get('MAN_REF', '0.01')) if m_ref is None else m_ref
  def one(x, u, eps):
    ms = jax.vmap(lambda To: softmin_sv(To)[0])(T(x, u, eps))
    return jp.sum(1.0 - ms / (ms + mref))
  def local(X, U, eps):
    vals = jax.vmap(one, (0, 0, None))(X[:-1], U, eps)
    gx, gu = jax.vmap(jax.jacfwd(one, argnums=(0, 1)), (0, 0, None))(X[:-1], U, eps)
    gX = jp.concatenate([gx, jp.zeros((1, X.shape[1]))])
    return jp.sum(vals), gX, gu
  return jax.jit(local)
