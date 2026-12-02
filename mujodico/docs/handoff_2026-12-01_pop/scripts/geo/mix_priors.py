"""mixture of oracle priors (e.g. SA-1 over nominal-path start times): mode columns averaged with weights, forces and
X_round from the first file. usage: mix_priors.py OUTPREFIX SEEDS PREFIX1 PREFIX2 ... (each <prefix>_s<seed>_round.npz)"""
import sys, os, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from wrench_lp import seeds_of
out, seeds, ins = sys.argv[1], sys.argv[2], sys.argv[3:]
for s in seeds_of(seeds):
    Z = [np.load(f'{p}_s{s}_round.npz') for p in ins]; U = np.mean([z['U_round'] for z in Z], 0); U[:, :4] = Z[0]['U_round'][:, :4]
    np.savez_compressed(f'{out}_s{s}_round.npz', X_round=Z[0]['X_round'], U_round=U)
print('ok', len(ins))
