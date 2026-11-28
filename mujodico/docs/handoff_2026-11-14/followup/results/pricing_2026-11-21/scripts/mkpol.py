"""Polish spec: the low-barrier, smoothing-to-zero tail of the one-shot recipe (250 iterations)."""
import json, sys
base = {"gauss_newton": False, "far_field_margin": 0.01, "velocity_bound": 5.0, "best_tol": 0.01,
        "match_lookahead": True, "cf_init": "physics"}
def P(s, it, mu_init, mu_min): return {"smoothing": s, "iters": it, "hess": [1, 0, 0], "mu_init": mu_init, "mu_min": mu_min, "accept": True}
sched = [P(1, 100, 1e-3, 1e-4), P(0.1, 50, 1e-4, 1e-4), P(0.01, 50, 1e-4, 1e-4), P(0.001, 50, 1e-4, 1e-4)]
task, seeds, label = sys.argv[1:4]
print(f"{task}|{seeds}|{label}|{json.dumps(dict(base, smoothing_schedule=sched))}|100")
