"""Clique sizes of the pin covers ('auto', 'raw', 'supp', 'hybrid') for a POP model (no build, no solve).
  python cover_sizes.py --model pinch_lift --N 15 --kw '{...}' [--covers auto,raw,supp]"""
import os, sys, json, argparse
HERE = os.path.dirname(os.path.abspath(__file__)); TAP = '/storage/ice1/5/3/gchou3/tap_sos_jax_paper'
sys.path[:0] = [TAP, os.path.dirname(HERE), HERE]
import numpy as np


def sizes(o, cover):
    from tap_sos_jax.ipm_mpc import pin_cover_by_name
    C = pin_cover_by_name(o, cover) if isinstance(cover, str) else cover
    n = sorted((len(c) for c in C), reverse=True)
    return dict(cover=cover if isinstance(cover, str) else 'list', n_cliques=len(n), max_clique=n[0], top=n[:6],
                max_block=(n[0] + 1) * (n[0] + 2) // 2, sum_block_sq=int(sum(((m + 1) * (m + 2) // 2) ** 2 for m in n)))


if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('--model', required=True); ap.add_argument('--N', type=int, default=15)
    ap.add_argument('--kw', default='{}'); ap.add_argument('--covers', default='auto,raw,supp'); ap.add_argument('--module', default='')
    a = ap.parse_args()
    if a.module: __import__(a.module)
    from pop_root import get_model
    o = get_model(a.model, a.N, 0, json.loads(a.kw))
    for c in a.covers.split(','):
        print(json.dumps(dict(model=a.model, N=a.N, kw=json.loads(a.kw), nx=o.nx, nu=o.nu, **sizes(o, c))), flush=True)
