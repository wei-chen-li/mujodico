"""why the IK rejects oracle (opposing-face) grasps: per candidate, max target miss vs env penetration vs free-slot clearance."""
import os, sys
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path[:0] = [HERE, os.path.join(os.path.dirname(HERE), 'geo')]
import numpy as np, mujoco
import cmp_stages as C, plan as PL
from kin import slot_core
from scene import sdf_world
seed = int(sys.argv[1]); n = int(sys.argv[2]) if len(sys.argv) > 2 else 12
S, K_, B, jaw, nw = C.setup(seed); m = S.m
O = list(np.load(os.path.join(C.CMP, f'oracle_{seed}.npz'))['C']); Pn = len(B['R'])
sc = sorted(((PL.mode_fixed(PL.for_sequence(B, c), c)[1], i) for i, c in enumerate(O)))
IKs = PL.IK(S, K_); names = [m.geom(g).name for g in B['slots']]
print('regions world normals', {j: np.round(v, 2).tolist() for j, v in enumerate(nw)})
print('region centres (body, mm)', {j: np.round(1e3 * r['c_body'], 0).tolist() for j, r in enumerate(B['R'])})
for sl, i in sc[:n]:
    c = O[i]; Bc = PL.for_sequence(B, c); rmf, _ = PL.mode_fixed(Bc, c)
    X, errs, cps, path = PL.ik_plan(S, K_, Bc, c, IKs, r_mf=rmf)
    k = int(np.argmax(errs)); IKs.set(X[k + 1], path[k + 1])
    # breakdown at worst knot: free-slot clearance, env penetration, per-slot target miss
    og = S.objects[0]['geoms']; fr = {}
    for ii, g in enumerate(B['slots']):
        cc, r = slot_core(m, IKs.d, g, 5); fr[names[ii]] = round(1e3 * (min(sdf_world(m, IKs.d, e, p) for e in og for p in cc) - r), 1)
    print(f'slack {sl:.3f} grasp {dict(zip(names, c[-1].tolist()))} kg {Bc["k_lift"]} errmax {1e3*errs.max():.1f} mm at k {k}; '
          f'per-knot mm {np.round(1e3*errs,1).tolist()}; env {1e3*IKs.last_env:.1f}; slot-object gap mm {fr}; jaws {np.round(X[k+1][-2:],4).tolist()}', flush=True)

print('---- final-knot target geometry vs the robot (core distances, mm)')
sl_ = B['slots']; ix = [K_.idx[g] for g in sl_]
print('sampled pair ranges', {f'{names[a]}-{names[b]}': (round(1e3*K_.Dmin[ix[a], ix[b]], 1), round(1e3*K_.Dmax[ix[a], ix[b]], 1)) for a in range(4) for b in range(a+1, 4)})
for sl, i in sc[:n]:
    c = O[i]; Bc = PL.for_sequence(B, c); rmf, _ = PL.mode_fixed(Bc, c); cps = PL.contact_points(B, c, S, None, r_mf=rmf)
    path = PL.object_path(S, Bc); k = B['N'] - 1; pos, R = path[k + 1]
    tg = {a: pos + R @ (cps[(k, a)][0] + (IKs.rad[sl_[a]] - PL.SQ_GEO) * cps[(k, a)][1]) for a in range(4) if (k, a) in cps}
    D = {f'{names[a]}-{names[b]}': round(1e3*np.linalg.norm(tg[a]-tg[b]), 1) for a in tg for b in tg if a < b}
    pts = {names[a]: np.round(1e3*cps[(k, a)][0], 0).tolist() for a in tg}
    print(f'grasp {c[-1].tolist()} target pts(body) {pts} dists {D}')
