"""Collision-free nominal path for the planned free body (object level), from the scene geometry only.
A* over the body position on a grid (orientation interpolated from start to goal by path fraction), collision = any of the
body's surface samples inside the environment (static bodies included) by more than TOL; start / goal cells exempt (the body
rests there). Shortcut by line-of-sight; returns the straight line when it is already free."""
import heapq
import numpy as np
from scipy.spatial.transform import Rotation, Slerp
from scene import sdf_world

STEP, MARGIN_BOX, Z_UP, TOL = 0.015, 0.10, 0.15, 5e-4
import os
COST = os.environ.get('OBJPATH_COST', 'work')   # 'work': mechanical work (support sliding friction + lifting); 'length': shortest
EPS_LEN, GAP_ON = 0.01, 1e-3                    # tie-break weight on length (per m, in units of m g); support counted touching below this gap


def _pts(S, o, n=60):
    P = o['patches']['p']; idx = np.linspace(0, len(P) - 1, min(n, len(P))).astype(int)
    sp = np.array([s_['p'] for s_ in o['supports']]) if o['supports'] else np.zeros((0, 3))
    return np.concatenate([P[idx], sp])


def plan(S, AM):
    m, d = S.m, S.d; o = AM.o; env = AM.env_geom_ids; pts = _pts(S, o)
    p0 = np.array(o['start'][:3]); pg = np.array(o['goal'][:3])
    R0 = Rotation.from_quat(np.roll(o['start'][3:], -1)); Rg = Rotation.from_quat(np.roll(o['goal'][3:], -1))
    sl = Slerp([0, 1], Rotation.concatenate([R0, Rg])); L = np.linalg.norm(pg - p0) + 1e-9
    _memo = {}
    def _mind(p, frac):   # min signed distance of the body's samples to the environment at (p, frac), memoized on a 1 mm grid
        kk = tuple(np.round(p / 1e-3).astype(int)) + (round(frac, 3),)
        if kk not in _memo:
            R = sl([min(max(frac, 0.0), 1.0)]).as_matrix()[0]; W = p + pts @ R.T
            _memo[kk] = min(sdf_world(m, d, e, w) for e in env for w in W)
        return _memo[kk]
    def free(p, frac): return _mind(p, frac) >= -TOL
    def frac_of(p): return float(np.clip(np.dot(p - p0, pg - p0) / L ** 2, 0, 1))
    def seg_free(a, b, n=None):
        n = n or max(2, int(np.linalg.norm(b - a) / (STEP / 2)))
        return all(free(a + t * (b - a), frac_of(a + t * (b - a))) for t in np.linspace(0, 1, n)[1:-1])
    mu = min([s_['mu'] for s_ in o['supports']] or [0.5]); gz = 9.81
    def touching(p, frac): return _mind(p, frac) < GAP_ON
    def step_cost(a, b):   # work per unit m g: lift against gravity + sliding friction while touching a support, + small length term
        dlt = b - a; L_ = float(np.linalg.norm(dlt))
        if COST != 'work': return L_
        mid = 0.5 * (a + b); slide = mu * float(np.linalg.norm(dlt[:2])) if touching(mid, frac_of(mid)) else 0.0
        return max(float(dlt[2]), 0.0) + slide + EPS_LEN * L_
    def seg_cost(a, b, n=None):
        n = n or max(2, int(np.linalg.norm(b - a) / (STEP / 2))); P_ = [a + t * (b - a) for t in np.linspace(0, 1, n)]
        return sum(step_cost(P_[i], P_[i + 1]) for i in range(n - 1))
    if seg_free(p0, pg) and (COST != 'work' or not touching(0.5 * (p0 + pg), 0.5)): return [p0, pg], 'straight'
    lo = np.minimum(p0, pg) - MARGIN_BOX; hi = np.maximum(p0, pg) + MARGIN_BOX; lo[2] = min(p0[2], pg[2]); hi[2] = max(p0[2], pg[2]) + Z_UP
    key = lambda p: tuple(np.round((p - lo) / STEP).astype(int)); pos = lambda c: lo + np.array(c) * STEP
    start, goal = key(p0), key(pg); nb = [(i, j, k) for i in (-1, 0, 1) for j in (-1, 0, 1) for k in (-1, 0, 1) if (i, j, k) != (0, 0, 0)]
    openq = [(0.0, start)]; g = {start: 0.0}; parent = {start: None}; seen = set()
    while openq:
        _, c = heapq.heappop(openq)
        if c in seen: continue
        seen.add(c)
        if c == goal: break
        for dn in nb:
            c2 = (c[0] + dn[0], c[1] + dn[1], c[2] + dn[2]); p2 = pos(c2)
            if np.any(p2 < lo - 1e-9) or np.any(p2 > hi + 1e-9): continue
            if c2 != goal and not free(p2, frac_of(p2)): continue
            ng = g[c] + step_cost(pos(c), p2)
            if ng < g.get(c2, np.inf):
                hh = (max(pg[2] - p2[2], 0.0) + EPS_LEN * np.linalg.norm(pg - p2)) if COST == 'work' else np.linalg.norm(pg - p2)
                g[c2] = ng; parent[c2] = c; heapq.heappush(openq, (ng + hh, c2))
    if goal not in parent: return [p0, pg], 'no path found (straight used)'
    path = []; c = goal
    while c is not None: path.append(pos(c)); c = parent[c]
    path = [p0] + path[::-1][1:-1] + [pg]
    out = [path[0]]; i = 0                            # shortcut
    while i < len(path) - 1:
        j = len(path) - 1
        while j > i + 1 and not (seg_free(path[i], path[j]) and seg_cost(path[i], path[j]) <= sum(seg_cost(path[q], path[q + 1]) for q in range(i, j)) + 1e-9): j -= 1
        out.append(path[j]); i = j
    return out, f'A* {len(out)} waypoints'


def resample(way, n):
    way = np.array(way); seg = np.r_[0, np.cumsum(np.linalg.norm(np.diff(way, axis=0), axis=1))]
    s = np.linspace(0, seg[-1], n); return np.array([np.array([np.interp(x, seg, way[:, c]) for c in range(3)]) for x in s])
