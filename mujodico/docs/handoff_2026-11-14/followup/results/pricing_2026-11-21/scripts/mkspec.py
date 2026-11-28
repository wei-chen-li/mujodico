"""Test 1 specs: tie the law smoothing to the barrier parameter (one start)."""
import json, sys
base = {"gauss_newton": False, "far_field_margin": 0.01, "velocity_bound": 5.0,
        "best_tol": 0.01, "match_lookahead": True}
def P(s, it, mu_init=None, mu_min=None, accept=False):
    d = {"smoothing": s, "iters": it, "hess": [1, 0, 0]}
    if mu_init is not None: d["mu_init"] = mu_init
    if mu_min is not None: d["mu_min"] = mu_min
    if accept: d["accept"] = True
    return d
tail = [P(0.1, 50, 1e-4, 1e-4, True), P(0.01, 50, 1e-4, 1e-4, True), P(0.001, 50, 1e-4, 1e-4, True)]
arms = {
  # existing single-start recipes (H with mu0 = 0.1 / 1e-3)
  'B01':   [P(1, 100, 0.1), P(1, 100, 1e-3, 1e-4, True)] + tail,
  'B001':  [P(1, 100, 1e-3), P(1, 100, 1e-3, 1e-4, True)] + tail,
  # tied: smoothing multiplier = c * mu, mu pinned per phase (mu_init = mu_min)
  'T1000': [P(100, 75, 0.1, 0.1), P(10, 75, 1e-2, 1e-2), P(1, 50, 1e-3, 1e-3, True)] + tail,
  'T100':  [P(10, 100, 0.1, 0.1), P(1, 100, 1e-2, 1e-2, True), P(0.1, 50, 1e-3, 1e-3, True),
            P(0.01, 50, 1e-4, 1e-4, True), P(0.001, 50, 1e-4, 1e-4, True)],
  # control: same smoothing ladder as T1000 but mu low throughout (untied)
  'U1e-3': [P(100, 75, 1e-3, 1e-3), P(10, 75, 1e-3, 1e-3), P(1, 50, 1e-3, 1e-4, True)] + tail,
  # control: same smoothing ladder as T1000 but mu high until the base smoothing (untied the other way)
  'V0.1':  [P(100, 75, 0.1, 0.1), P(10, 75, 0.1, 0.1), P(1, 50, 1e-3, 1e-4, True)] + tail,
}
for a, s in arms.items():
    assert sum(q['iters'] for q in s) == 350, a
task, seeds = sys.argv[1], sys.argv[2]
for a in (sys.argv[3].split(',') if len(sys.argv) > 3 else arms):
    print(f"{task}|{seeds}|{a}|{json.dumps(dict(base, smoothing_schedule=arms[a]))}|100")
