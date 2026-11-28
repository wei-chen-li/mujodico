"""Analyze a diag_task.py npz for an Allegro task: per-contact force/geometry per iterate, joint limits, trace."""
import sys, re, numpy as np, mujoco
from mujodico.examples.benchmark_ippas import make_task
from mujodico.trajopt._src.fatrop_ref import ippas
path, name, seed = sys.argv[1], sys.argv[2], int(sys.argv[3])
ks_show = [int(k) for k in sys.argv[4].split(',')] if len(sys.argv) > 4 else [1, 5, 12, 30, 60, 150]
d = np.load(path, allow_pickle=True); task = make_task(name, seed); m = task.model
pairs = list(d['pairs']); cfi = list(d['cf_index']); ncf = d['cfs_1'].shape[1]
ncomp = [(cfi[i+1] if i + 1 < len(cfi) else ncf) - cfi[i] for i in range(len(cfi))]
def gid(s): return int(s[4:]) if s.startswith('geom') else mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, s)
def bname(g): return mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, int(m.geom_bodyid[g])) or f'body{m.geom_bodyid[g]}'
pn = ['|'.join(bname(gid(g)) for g in p.split('|')) for p in pairs]
nq, nv = m.nq, m.nv
lb, ub = task.x_bounds
tr = d['trace']; xg = d['xgoal']
def qerr(x): q = x[19:23] / np.linalg.norm(x[19:23]); return 1 - (q @ xg[19:23]) ** 2
ks = sorted(int(k.split('_')[1]) for k in d.files if k.startswith('xs_'))
print(f'{name} seed {seed}: goal angle {np.rad2deg(2*np.arctan2(xg[22], xg[19])):.1f} deg, goal pos offset {np.round(xg[16:19]-d["x0"][16:19], 3)}')
print(f"{'k':>4} {'goal':>8} {'qerr_T':>8} {'poserr_T':>8} {'maxF':>8} {'resid':>8} {'nTouch':>6} {'nGhost':>6} {'jntviol':>7} {'max|qd|':>7}")
for k in ks:
    xs, cfs, fcs, dist = d[f'xs_{k}'], d[f'cfs_{k}'], d[f'fcs_{k}'], d[f'dist_{k}']
    n = np.stack([cfs[:, cfi[i]:cfi[i]+ncomp[i]].sum(1) for i in range(len(cfi))], 1)
    touch = (dist[:-1] < 0.003)
    ghost = ((n > 0.05) & (dist[:-1] > 0.01)).any(0).sum()
    viol = ((xs[:, :nq] < lb[:nq] - 1e-6) | (xs[:, :nq] > ub[:nq] + 1e-6)).any(1).sum()
    ge = d['rows'][ks.index(k), 1]
    print(f"{k:4d} {ge:8.4f} {qerr(xs[-1]):8.4f} {np.linalg.norm(xs[-1,16:19]-xg[16:19]):8.4f} {np.abs(cfs).max():8.3f} {np.abs(cfs-fcs).max():8.3f} {touch.any(0).sum():6d} {ghost:6d} {viol:7d} {np.abs(xs[:, nq:]).max():7.2f}")
for k in [kk for kk in ks_show if kk in ks]:
    xs, cfs, fcs, dist = d[f'xs_{k}'], d[f'cfs_{k}'], d[f'fcs_{k}'], d[f'dist_{k}']
    print(f'--- k={k}: contacts with lifted normal > 0.02 (sorted by force)')
    rows = []
    for i in range(len(cfi)):
        n = cfs[:, cfi[i]:cfi[i]+ncomp[i]].sum(1); fn = fcs[:, cfi[i]:cfi[i]+ncomp[i]].sum(1)
        if n.max() > 0.02:
            rows.append((n.max(), f"   {pn[i]:28s} maxN={n.max():7.3f} physN={fn.max():7.3f} resid={np.abs(n-fn).max():7.3f} touch={int((dist[:-1,i]<0.003).sum()):3d}/{len(n)} mindist={dist[:,i].min():8.4f} stages_with_force={int((n>0.02).sum()):3d} first_t={int(np.argmax(n>0.02)):3d}"))
    for _, r in sorted(rows, key=lambda t: -t[0])[:10]: print(r)
mode = tr[:, 1]; ap = tr[:, 9]
print(f'\ntrace: {len(tr)} rows, restoration rows={int((mode==1).sum())}, first resto iter={int(tr[np.argmax(mode==1),0]) if (mode==1).any() else -1}, median alpha_pr={np.median(ap[1:]):.3f}, steps with alpha<1e-3: {int((ap[1:]<1e-3).sum())}, final inf_pr={tr[-1,3]:.2e} inf_du={tr[-1,4]:.2e}, min inf_pr={tr[:,3].min():.2e}')
print(ippas.IpPasSolver.format_trace(tr[-6:]))
