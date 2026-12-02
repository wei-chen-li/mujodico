"""pop_round.py with the geo models registered and a parent-aware plan classifier (generated / subdivided patches map
back to M1a faces: parent 0 = +y, 1 = -y, 2 = top). Same CLI as pop_round.py. Worker processes are spawned, so the
registration happens at import of this module in every worker (pop_round.evaluate -> model -> get_model)."""
import os, sys
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path[:0] = [os.path.dirname(HERE), HERE]
import numpy as np
import pop_gen  # noqa: F401
import pop_round as PR
_cls = PR.classify


def classify(o, X, U):
    if o.name != 'gen_pinch': return _cls(o, X, U)
    m = PR.modes_of(o, U); P = o.meta['n_contact']; ny = [n[0] for n in o.meta['patch_n']] + [0.0] * 64
    side = np.vectorize(lambda v: (1 if ny[v] > 0.5 else (-1 if ny[v] < -0.5 else 0)) if v < P else 0)(m)
    cz = X[:, 1]; held = (side[:, 0] == 1) & (side[:, 1] == -1); rise = np.diff(cz) > 1e-4   # opposed side contacts
    if not rise.any(): return 'NONE'
    return 'LIFT-HELD' if held[rise].all() else 'ONE-SIDED'


PR.classify = classify
_model = PR.model
def model(name, N, seed, kw):
    import pop_gen  # noqa: F401  (spawned workers)
    return _model(name, N, seed, kw)
PR.model = model
if __name__ == '__main__': PR.main()
