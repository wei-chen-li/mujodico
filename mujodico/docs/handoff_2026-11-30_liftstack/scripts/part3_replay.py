"""E0-b part 3: replay stored cube-lift plans under the judge's law with TGATE / elliptic cones (HV2, second half).
Plans: LF1 (FPJMR at dt 0.05, GPU quick, s40-59; 15 raw solves, all fragile at dt/2) and FPJMR misses (nx, seeds
40 46 50 52 55).  Per plan and arm: final metric (GripperCubeLift scores the final state), cube z at T and max lift,
peak cube speed, steps with both pads within 1 mm, and the share of the robot->cube impulse carried by pad
contacts at dist > 0 (all steps; |F| and the upward part).
usage: part3_replay.py <arms comma> <out.txt>
"""
import os, sys, time
sys.path.insert(0, 'mujodico/docs/handoff_2026-11-30_liftstack/scripts')
from e0common import *  # noqa
import simtools
from mujodico.trajopt._src.transcriptions import _extract_contact_indices

ARMS = sys.argv[1].split(',')
OUT = sys.argv[2]
LF = 'mujodico/docs/handoff_2026-11-29_pace/results/fine/plans/LF1_GripperCubeLift_{}.npz'
FP = 'mujodico/docs/handoff_2026-11-25_mech/results/nx/plans/FPJMR_GripperCubeLift_{}.npz'
LF1_SOLVES = (41, 42, 43, 44, 45, 46, 47, 49, 50, 51, 54, 55, 56, 57, 59)
PLANS = [('LF1', s, LF.format(s)) for s in LF1_SOLVES] + [('FPJMR-miss', s, FP.format(s)) for s in (40, 46, 50, 52, 55)]
TASK = 'GripperCubeLift'
lines = []
def say(s=''):
  print(s, flush=True); lines.append(s)

say(f'E0-b part 3  {time.strftime("%Y-%m-%d %H:%M")}  arms {ARMS}')
say('label seed | arm | metric@T  cube z@T (mm above start)  max lift  peak |v|  pad-held steps | far share |F|  far share up (pad->cube)')
res = {}
for arm in ARMS:
  mod = configure(arm)
  t0 = T.TASKS[TASK](PLANS[0][1]); mod(t0.model)
  J = Judge(t0)
  m = t0.model
  mx = mjx.put_model(m, impl='jax', contact_approximation=t0.contact_approx, contact_smoothing=0.0)
  cfa, _ = _extract_contact_indices(mx)
  fwd = jax.jit(jax.vmap(lambda q, v: mjx.forward(mx, mjx.make_data(mx, impl=mx.impl).replace(qpos=q, qvel=v))._impl.contact))
  A = m.body('cubeA').id; a = T._qpos_adr(m, 'cubeA'); va = m.nq + int(m.jnt_dofadr[m.joint('cubeA').id])
  PAD = {m.geom(n).id for n in ('pad0', 'pad1', 'padr0', 'padr1')}
  PL = {m.geom(n).id for n in ('pad0', 'pad1')}; PR = {m.geom(n).id for n in ('padr0', 'padr1')}
  ellip = arm == 'ellip'
  for lab, s, f in PLANS:
    t = T.TASKS[TASK](s); mod(t.model)
    us = np.load(f)['us']
    X, cfs = J.rollout(t, us)
    met = simtools.metric(t, X[-1])
    z = X[:, a + 2] - X[0, a + 2]
    vmax = float(np.max(np.linalg.norm(X[:, va:va + 3], axis=1)))
    C = fwd(jp.asarray(X[:-1, :m.nq]), jp.asarray(X[:-1, m.nq:m.nq + m.nv]))
    geom, dist, frame, ea, dim, fric = map(np.asarray, (C.geom, C.dist, C.frame, C.efc_address, C.dim, C.friction))
    N_ = dist.shape[0]   # some contact fields are static (not batched by vmap): broadcast them
    bc = lambda a, nd: a if a.ndim == nd else np.broadcast_to(a, (N_,) + a.shape)
    geom, frame, ea, dim, fric = bc(geom, 3), bc(frame, 4), bc(ea, 2), bc(dim, 2), bc(fric, 3)
    Fall = Ffar = Uall = Ufar = 0.0; held = 0
    for k in range(us.shape[0]):
      dl = dr = 1e9
      for i in range(dist.shape[1]):
        g0, g1 = int(geom[k, i, 0]), int(geom[k, i, 1])
        if not ({g0, g1} & PAD) or m.geom_bodyid[g0] != A and m.geom_bodyid[g1] != A:
          continue
        if {g0, g1} & PL: dl = min(dl, dist[k, i])
        if {g0, g1} & PR: dr = min(dr, dist[k, i])
        if ea[k, i] < 0: continue
        pos = int(np.searchsorted(cfa, ea[k, i]))
        sgn = 1.0 if m.geom_bodyid[g1] == A else -1.0
        n, t1, t2 = frame[k, i]
        if ellip:
          fe = cfs[k, pos:pos + 3]; fv = fe[0] * n + fe[1] * t1 + fe[2] * t2
        else:
          mu = fric[k, i, :2]; fe = cfs[k, pos:pos + 4]
          fv = fe[0] * (n + mu[0] * t1) + fe[1] * (n - mu[0] * t1) + fe[2] * (n + mu[1] * t2) + fe[3] * (n - mu[1] * t2)
        fv = sgn * fv
        Fall += np.linalg.norm(fv); Uall += max(fv[2], 0.0)
        if dist[k, i] > 0:
          Ffar += np.linalg.norm(fv); Ufar += max(fv[2], 0.0)
      held += int(dl < 1e-3 and dr < 1e-3)
    res[(lab, s, arm)] = (met, z[-1], z.max(), vmax)
    say(f'{lab:10s} {s:3d} | {arm:9s} | {met:7.4f} {1e3*z[-1]:7.1f} {1e3*z.max():7.1f} {vmax:5.2f} {held:3d} | '
        f'{Ffar/max(Fall,1e-9):5.2f} {Ufar/max(Uall,1e-9):5.2f}')
  open(OUT, 'w').write('\n'.join(lines) + '\n')

say('\nSummary (cube off the table at T = z@T > 40 mm; solved = metric < 0.01)')
for lab in ('LF1', 'FPJMR-miss'):
  for arm in ARMS:
    rr = [v for (l, s, a_), v in res.items() if l == lab and a_ == arm]
    say(f'  {lab:10s} {arm:9s} n {len(rr):2d}  solved {sum(r[0] < 0.01 for r in rr):2d}  off-table@T {sum(r[1] > 0.04 for r in rr):2d}  '
        f'lift>10mm anytime {sum(r[2] > 0.01 for r in rr):2d}  median peak |v| {np.median([r[3] for r in rr]):.2f}')
tgate_patch.disable()
open(OUT, 'w').write('\n'.join(lines) + '\n')
