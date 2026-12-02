"""pop_round.py with a Markov (transition-feasible) mode sampler for push_t_mj2 (E1; D-samp 'Markov' variant).

push_t_mj2's free cells make the mode sequence a path in a known transition graph (a contact step on face j starts in
face j's cell; a free step keeps both ends in one cell; consecutive cells overlap at a vertex). pop_round's
independent per-stage samples almost never respect it (E1: 0-1 of 16 base candidates feasible). This wrapper replaces
pop_round.candidates by: Viterbi (most probable feasible path under the first moments), then forward-filtering
backward-sampling (FFBS) of feasible paths with the moments as per-stage weights (temperatures 1 and 2), and filters
pop_round.neighbors (switching-time local search) to feasible paths. Everything else is pop_round.main unchanged.
The transition graph is model geometry (which region a step may start in), not a cost term.

  python pop_round_pt.py --model push_t_mj2 --N 28 --seed 3 --traj ... --K 16 --out ...
"""
import os, sys
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE]
import numpy as np
import pop_round as PR
import pop_models_pusht as PT

NF = 8; NC = 6


def graph(p0):
    """allowed[m, m'] for consecutive steps; start[m] for step 0 (p0 = pusher start in the T frame)."""
    M = NF + NC; A = np.zeros((M, M), bool); CL = PT.cells()
    def end_cells(m): return {PT.FACE_CELL[m]} if m < NF else {m - NF, (m - NF + 1) % NC, (m - NF - 1) % NC}
    def start_cell(m): return PT.FACE_CELL[m] if m < NF else m - NF
    for m in range(M):
        E = end_cells(m)
        for m2 in range(M):
            A[m, m2] = start_cell(m2) in E
    c0 = {c for c in range(NC) if PT.in_cell(CL[c], p0)}
    S = np.array([start_cell(m) in c0 for m in range(M)])
    return A, S


def feasible(m, A, S):
    m = np.asarray(m).ravel()
    return bool(S[m[0]] and all(A[m[k], m[k + 1]] for k in range(len(m) - 1)))


def viterbi(P, A, S):
    N, M = P.shape; L = np.log(np.clip(P, 1e-9, None)); NEG = -1e18
    V = np.where(S, L[0], NEG); B = np.zeros((N, M), int)
    for k in range(1, N):
        sc = V[:, None] + np.where(A, 0., NEG); B[k] = sc.argmax(0); V = sc.max(0) + L[k]
    m = np.zeros(N, int); m[-1] = V.argmax()
    for k in range(N - 1, 0, -1): m[k - 1] = B[k, m[k]]
    return m


def ffbs(P, A, S, rng, temp=1.0):
    N, M = P.shape; Q = np.clip(P, 1e-9, None) ** (1 / temp)
    al = np.zeros((N, M)); al[0] = Q[0] * S; al[0] /= al[0].sum()
    for k in range(1, N):
        a = (al[k - 1] @ A.astype(float)) * Q[k]; al[k] = a / a.sum()
    m = np.zeros(N, int); m[-1] = rng.choice(M, p=al[-1])
    for k in range(N - 2, -1, -1):
        w = al[k] * A[:, m[k + 1]]; m[k] = rng.choice(M, p=w / w.sum())
    return m


_STATE = {}


def candidates(o, P, MM, rng, K, sampler='indep', temp=1.0):
    A, S = graph(np.asarray(o.x0)[4:6]); _STATE['AS'] = (A, S)
    Pg = P[:, 0, :]; C = {}
    C['viterbi'] = viterbi(Pg, A, S)[:, None]
    tries = 0; seen = {tuple(C['viterbi'].ravel())}
    while len(C) < K and tries < 50 * K:
        tries += 1; t = temp if tries % 2 else 2 * temp
        m = ffbs(Pg, A, S, rng, t)
        if tuple(m) in seen: continue
        seen.add(tuple(m)); C[f'ffbs{t:g}_{tries}'] = m[:, None]
    return C


_neighbors = PR.neighbors


def neighbors(m, P):
    A, S = _STATE['AS']
    return [(t, mm) for t, mm in _neighbors(m, P) if feasible(mm[:, 0], A, S)]


PR.candidates = candidates
PR.neighbors = neighbors

if __name__ == '__main__': PR.main()
