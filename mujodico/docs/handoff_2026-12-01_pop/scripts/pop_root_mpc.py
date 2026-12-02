"""REL for many seeds of one R2P model with ONE build: x0-pinned chain (tap ipm_mpc.MPCSolver, merged 'auto' cover, as
paper_runs/contact_mpc.py), retargeted per seed with set_x0 (only x0 differs between seeds of push_t_mj). No sieve /
facial reduction (MPCSolver does not use them). Output per seed: <out>/N{N}_s{seed}_round.npz (X_round, U_round first
moments, as pop_root.py, so pop_round.py --traj reads it) and a json row in <out>/root_mpc.jsonl.

  python pop_root_mpc.py --model push_t_mj --N 28 --seeds 0:30 --out results/e1/root
"""
import os, sys
HERE = os.path.dirname(os.path.abspath(__file__))
TAP = '/storage/ice1/5/3/gchou3/tap_sos_jax_paper'
sys.path[:0] = [TAP, HERE]
os.environ.setdefault('JAX_ENABLE_X64', '1'); os.environ.setdefault('XLA_PYTHON_CLIENT_PREALLOCATE', 'false')
import argparse, json, time
import numpy as np


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--model', required=True); ap.add_argument('--N', type=int, required=True)
    ap.add_argument('--seeds', required=True); ap.add_argument('--out', required=True)
    ap.add_argument('--max-iter', type=int, default=80); ap.add_argument('--cover', default='auto')
    a = ap.parse_args(); os.makedirs(a.out, exist_ok=True)
    t00 = time.perf_counter()
    import jax
    from tap_sos_jax.ipm_mpc import MPCSolver, first_moments
    from tap_sos_jax.ipm_nt import enable_compile_cache
    import incumbent as INC
    from pop_root import get_model
    enable_compile_cache()
    s0, s1 = (int(v) for v in a.seeds.split(':'))
    o = get_model(a.model, a.N, s0)
    opts = dict(max_iter=a.max_iter, sep='primal', kkt_exact=True, dual_refine=2, basis='markowitz', switch_kres=1e-8, refine32=3,
                dual_refine_tol=.01, diag=False, cert_every=2, explicit_max=1200, cscale='auto', prec='f64')
    t = time.perf_counter(); S = MPCSolver(o, opts, cover=a.cover); build_s = time.perf_counter() - t
    head = dict(model=a.model, N=a.N, import_s=t - t00, build_total_s=build_s, chain_build_s=S.build_s, setup_s=S.setup_s,
                jit_s=S.jit_s, gpu=str(jax.devices()[0]))
    print('BUILD', json.dumps(head), flush=True)
    for seed in range(s0, s1):
        os_ = get_model(a.model, a.N, seed)
        t = time.perf_counter(); S.set_x0(np.asarray(os_.x0, float)); r = S.solve(); solve_s = time.perf_counter() - t
        X, U = first_moments(S, r['state']); X[0] = os_.x0
        np.savez_compressed(f'{a.out}/N{a.N}_s{seed}_round.npz', X_round=X, U_round=U)
        rep = INC.generic_report(os_, X, U)
        rec = dict(head, seed=seed, x0=np.asarray(os_.x0).tolist(), solve_s=solve_s, status=str(r.get('status')),
                   iterations=int(r.get('iterations', -1)), lb=float(r['best_lb']) if r.get('best_lb') is not None else None,
                   pobj=float(r.get('pobj', np.nan)), round_viol=rep['max_constraint_violation'],
                   round_cost=INC.cost(os_, X, U), lam_maxprob=float(np.mean(np.max(np.clip(U[:, 4:], 0, None), 1))))
        with open(f'{a.out}/root_mpc.jsonl', 'a') as f: f.write(json.dumps(rec) + '\n')
        print('RESULT', json.dumps(rec), flush=True)


if __name__ == '__main__': main()
