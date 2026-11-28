"""Unit checks of ROUND_MODE=ncyl: gap and contact point identical to the package collider; normal = radial for side contacts
(g 1), = true normal for top contacts and for g -> 0; finite derivatives; frames orthonormal."""
import os, sys, types
import numpy as np
import mechlib as M
import jax, jax.numpy as jp
import round_patch as RP
from mujodico.mjx._src import collision_primitive as CP
bh = np.array([0.025, 0.025, 0.025]); sr = 0.006
def get(g):
  col = RP.make_collider(None, dict(g=g, gj=0.0, scope='robot', mode='ncyl'))
  one = [c.cell_contents for c in col.__closure__ if isinstance(c.cell_contents, types.FunctionType) and c.cell_contents.__name__ == 'one'][0]
  return jax.jit(lambda sp, bp, bm, gg: one(sp, sr, bp, bm, jp.asarray(bh), gg))
f = get(1.0)
box = jax.jit(lambda sp, bp, bm: CP._sphere_box(sp, sr, bp, bm, jp.asarray(bh), 0.001 * 0.025))
rng = np.random.default_rng(0); e_d = e_p = e_side = e_top = e_g0 = 0.0; nonfin = 0; e_orth = 0.0
for i in range(1000):
  sp = rng.uniform(-0.1, 0.1, 3); bp = rng.uniform(-0.02, 0.02, 3)
  a = rng.uniform(-np.pi, np.pi); bm = np.array([[np.cos(a), -np.sin(a), 0], [np.sin(a), np.cos(a), 0], [0, 0, 1.0]])
  d, pos, fr = f(jp.asarray(sp), jp.asarray(bp), jp.asarray(bm), 1.0)
  d0, p0, n0 = box(jp.asarray(sp), jp.asarray(bp), jp.asarray(bm))
  e_d = max(e_d, abs(float(d - d0))); e_p = max(e_p, float(jp.abs(pos - p0).max()))
  fr = np.asarray(fr); e_orth = max(e_orth, np.abs(fr @ fr.T - np.eye(3)).max())
  p = bm.T @ (sp - bp); tl = -(bm.T @ np.asarray(n0))
  if abs(tl[2]) < 1e-9:      # pure side contact: normal must be the horizontal radial direction
    rad = np.array([p[0], p[1], 0]) / np.hypot(p[0], p[1]); e_side = max(e_side, np.abs(fr[0] - bm @ -rad).max())
  if abs(abs(tl[2]) - 1) < 1e-9:   # top / bottom: unchanged
    e_top = max(e_top, np.abs(fr[0] - np.asarray(n0)).max())
  _, _, fr0 = f(jp.asarray(sp), jp.asarray(bp), jp.asarray(bm), 1e-9)
  e_g0 = max(e_g0, np.abs(np.asarray(fr0)[0] - np.asarray(n0)).max())
  g = jax.jacfwd(lambda s_: f(s_, jp.asarray(bp), jp.asarray(bm), 1.0)[2][0])(jp.asarray(sp))
  nonfin += not bool(jp.all(jp.isfinite(g)))
print(f'gap err {e_d:.1e} | contact point err {e_p:.1e} | side normal vs radial {e_side:.1e} | top normal vs true {e_top:.1e} | g->0 vs true {e_g0:.1e} | frame orthonormality {e_orth:.1e} | non-finite normal Jacobians {nonfin}')
