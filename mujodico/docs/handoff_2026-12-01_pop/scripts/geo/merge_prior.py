"""E0-c: map a merged-free relaxation (gen_pinch free='merged') onto the 6-mode cell model (pinch_lift):
contact columns copy, free mass split over the cells containing the mean pad point (pop_gen.merged_to_cells).
  python merge_prior.py --in results/geo/e0c_mrg --out results/geo/e0c_map --seeds 0-19 --kw '{...}'"""
import os, sys, json, argparse
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path[:0] = [os.path.dirname(HERE), HERE]
import numpy as np
import pop_gen, pop_models as PM
from wrench_lp import seeds_of
ap = argparse.ArgumentParser(); ap.add_argument('--in', dest='inp', required=True); ap.add_argument('--out', required=True)
ap.add_argument('--seeds', required=True); ap.add_argument('--kw', default='{}'); ap.add_argument('--N', type=int, default=15); ap.add_argument('--cell-model', default='pinch_lift')
a = ap.parse_args(); kw = json.loads(a.kw)
for s in seeds_of(a.seeds):
    kc = {k: v for k, v in kw.items() if k != 'free'}
    om = PM.make('gen_pinch', a.N, s, **dict(kc, free='merged')); oc = PM.make(a.cell_model, a.N, s, **dict(kc, **({'free': 'cells'} if a.cell_model == 'gen_pinch' else {})))
    z = np.load(f'{a.inp}_s{s}_round.npz'); X = z['X_round']; Uc = pop_gen.merged_to_cells(om, oc, X, z['U_round'])
    np.savez_compressed(f'{a.out}_s{s}_round.npz', X_round=X, U_round=Uc)
print('ok')
