"""S1 dev: ALPAS convergence history on one dumped spec, for option variants.
  python s1_probe.py Task:seed idx '{"hess":"exact","reg":1e-6}' [iters]"""
import os, sys, pickle, json, time, dataclasses
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import alpas_screen as AS, abstract_jax as AJ
import jax, jax.numpy as jp
jax.config.update('jax_default_device', jax.devices('cpu')[0])
import plan as PL, abstract as AB
from scene import Scene, load_task
from kin import Kin
from tap_sos_jax import alpas_fast
nm, _, sd = sys.argv[1].partition(':'); seed = int(sd); idx = [int(v) for v in sys.argv[2].split(',')]
variants = json.loads(sys.argv[3]); iters = int(sys.argv[4]) if len(sys.argv) > 4 else 600
if isinstance(variants, dict): variants = [variants]
D = pickle.load(open(os.path.join(PL.RES_DIR, 's1', f'specs_{nm}_{seed}.pkl'), 'rb'))
S = Scene(load_task(nm, seed)); S.seed = seed; K_ = Kin(S, 2000); AM = AB.AbstractModel(S, K_); T = D['T']
specs = [dict(on=sp['on'], env=env, pts=sp['pts'], nrm=sp['nrm'], grasp0=sp['grasp0'], objp0=[p for p, _ in sp['npath']]) for sp in D['specs'] for env in sp['envs']]
MJ = AJ.AbstractJax(AM, specs[0]['on'].shape[0]); gp = MJ.geom_params(T)
dev = AS._device()
for var in variants:
    xs = var.pop('xscale', None)
    opt = alpas_fast.Options(**dict(dict(max_iters=iters, hess='exact', reg=1e-6, parallel='auto', tol_p=1e-6, tol_d=1e-4, tol_d_loose=1e-3, tol_df=1e-9, tol_c=1e-6, mu_min=1e-9, hist=True), **var))
    for j in idx:
        sp = specs[j]; p = dict(gp); p.update(MJ.sched_params(sp['on'], sp['env']))
        v = MJ.initial_guess(sp['on'], T, pts=sp['pts'], nrm=sp['nrm'], env=sp['env'], grasp0=sp['grasp0'], objp0=sp['objp0'])
        X, U = MJ.to_xu(v, p['mg'])
        with jax.default_device(dev):
            sol = alpas_fast.AlpasFast(MJ.l, MJ.lf, MJ.g, MJ.h, None, MJ.N, MJ.nx, MJ.nu, jax.tree.map(jp.asarray, p))
            f = jax.jit(lambda p, X, U: sol.solve(p, X[0], jp.arange(MJ.N), X, U, None, None, None, opt))
            t = time.perf_counter(); r = f(jax.tree.map(jp.asarray, p), jp.asarray(X), jp.asarray(U)); jax.block_until_ready(r); t1 = time.perf_counter() - t
            t = time.perf_counter(); r = f(jax.tree.map(jp.asarray, p), jp.asarray(X), jp.asarray(U)); jax.block_until_ready(r); t2 = time.perf_counter() - t
        H = np.asarray(r['hist']); n = int(r['iters'])
        print(f'== {var} spec {j}: conv {bool(r["converged"])} iters {n} f {float(r["f"]):.5g} pinf {float(r["pinf"]):.2e} dinf {float(r["dinf"]):.2e}  compile+run {t1:.1f}s run {t2:.2f}s', flush=True)
        for k in list(range(0, n, max(1, n // 25))) + [n - 1]:
            print(f'   it {k:4d} f {H[k, 0]:.5g} pinf {H[k, 1]:.2e} dinf {H[k, 2]:.2e} mu {H[k, 3]:.0e} a {H[k, 4]:.2e}', flush=True)
        if D['ref'] and j < len(D['ref']): print('   IPOPT ref', D['ref'][j]['status'], D['ref'][j]['iters'], flush=True)
