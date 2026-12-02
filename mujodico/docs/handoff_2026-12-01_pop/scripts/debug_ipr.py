import os, sys, json
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, jax, jax.numpy as jnp
jax.config.update('jax_enable_x64', True)
import pop_round_ippas as PI, pop_round as R, incumbent as INC
from pop_root import get_model
o = get_model('pinch_lift', 15, 3, {"dmax": 0.03, "pad_dz": 0.02}); B = PI.Batched(o, max_iter=int(os.environ.get('MI', '20')))
z = np.load('results/e2/ts_A_s3_round.npz'); P = R.probs(o, z['U_round'])
C, _, _ = R.markov_candidates(o, P, np.random.default_rng(0), 4); tag, m = list(C.items())[0]
Xg, Ug = R.guess_for(o, m, z['X_round'], z['U_round']); prm, X, W = B.problem(o.x0, m, Xg, Ug)
print('ok', B.last_ok, 'neq', B.neq, 'nin', B.nin, 'active eq per stage', prm['m']['meq'].sum(1).astype(int).tolist())
# rank of the stage-0 equality Jacobian wrt W, and finiteness at the start
f = lambda X_, W_: B.solver.stage_equality(X_, W_, None, jax.tree.map(jnp.asarray, prm['m']))
for k in (0, 1, 5):
    J = np.asarray(jax.jacfwd(f, argnums=1)(jnp.asarray(X[k]), jnp.asarray(W[k])))
    act = prm['m']['meq'][k] > 0
    print('stage', k, 'eq rows', J.shape[0], 'rank wrt W', np.linalg.matrix_rank(J, 1e-9), 'finite', np.isfinite(J).all())
S = B.solver.solve(jax.tree.map(jnp.asarray, prm), X, W)
print('status', int(S.status), 'it', int(S.it), 'n_resto', int(S.n_resto))
st = S.stats; print({k: np.asarray(v).tolist() for k, v in (st._asdict() if hasattr(st, '_asdict') else {}).items()} if st is not None else None)
x = np.asarray(S.cur.x)[:, :o.nx] * B.xs; u = np.zeros((o.N, o.nu)); u[:, B.free_idx] = np.asarray(S.cur.w)[:, :B.nf] * B.us[B.free_idx]; u[:, B.lam_idx] = prm['m']['lam']
rep = INC.generic_report(o, x, u); print('IP-PAS viol', rep['max_constraint_violation'], 'cost', INC.cost(o, x, u))
r = R.solve_modes(o, m, Xg, Ug); print('IPOPT', r['status'], R.check(o, r['X'], r['U']))
