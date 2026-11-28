import json, sys
from mujodico.examples.benchmark_ippas import run, summarize
fails = [2, 5, 6, 10, 21, 24, 27, 31, 33, 35]
variants = {
  'default(mu_min=1e-2,no watchdog)': {},
  'paper(mu frozen after it1)': {'mu_update_max_iter': 1},
  'stock FATROP(mu_min=0,watchdog)': {'mu_min': 0.0, 'watchdog_shortened_iter_trigger': 10},
  'default, 400 iters': {'max_iter': 400},
  'exact Lagrangian Hessian': {'gauss_newton': False},
}
out = sys.argv[1]
for name, opt in variants.items():
    iters = opt.get('max_iter', 150)
    rows = run('PushSquareKnobTable', fails, iters, opt)
    n_ok = sum(r['goal_error'] < 0.01 for r in rows)
    st = {}
    for r in rows: st[r['status']] = st.get(r['status'], 0) + 1
    line = f'VARIANT {name}: recovered {n_ok}/{len(fails)}  statuses={st}  goal=' + ' '.join(f"{r['goal_error']:.3f}" for r in rows)
    print(line, flush=True)
    with open(out, 'a') as f: f.write(line + '\n')
