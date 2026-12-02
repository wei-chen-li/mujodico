"""Precompute plan.py's LP priors for many seeds in ONE process on the GPU (lp_ipm.solve_many), writing plan.py's own cache
files, so plan.py (CPU) finds them and skips its HiGHS solve. plan.py itself is unchanged.

    # on a GPU node, from the repo root:
    python mujodico/docs/handoff_2026-12-01_pop/scripts/auto/lp_prior_worker.py GripperCubeLift:40-79 AllegroBBarLift20H:0-19
    # or: sbatch ... scripts/auto/lp_prior_worker.sh GripperCubeLift:40-79

Output: <RES_DIR>/lp_<task>_<seed>_K<K>.npz with a (N, slots, regions) and slack (N,) exactly as plan.py writes them, plus
solver='lp_ipm', err, stage_obj. Existing files are kept unless --force. A seed whose IPM did not converge (any stage
error > --max-err) is NOT written, so plan.py falls back to HiGHS for it.
Why one process: per process, loading the cached LP structure (~2 s) and the compiled solver (~2 s) dominate; after that a
batch of 10 seeds costs ~0.06 s/seed vs ~0.3 s for one seed alone.
Scene / Kin / build (CPU, ~1-4 s per seed) run in a spawn pool; meanwhile a thread loads (or compiles) the GPU solver
for the expected batch size (lp_ipm.warm).
"""
import os, sys, time, argparse
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, '..', '..', '..', '..', '..'))
sys.path[:0] = [HERE, os.path.join(os.path.dirname(HERE), 'geo')]


def parse_spec(spec):
    nm, _, sd = spec.partition(':'); seeds = []
    for part in (sd or '0').split(','):
        if '-' in part: lo, hi = part.split('-'); seeds += list(range(int(lo), int(hi) + 1))
        else: seeds.append(int(part))
    return nm, seeds


def _build(args):
    """same calls as plan.py main(): Scene(load_task(nm, seed)); Kin(S, 3000); L.build(S, K_, Kreg=K)."""
    nm, seed, K = args
    os.environ.setdefault('JAX_PLATFORMS', 'cpu')
    sys.path[:0] = [HERE, os.path.join(os.path.dirname(HERE), 'geo')]
    import lp as L
    from scene import Scene, load_task
    from kin import Kin
    S = Scene(load_task(nm, seed)); K_ = Kin(S, 3000); B = L.build(S, K_, Kreg=K)
    return seed, {k: B[k] for k in ('R', 'slots', 'patches', 'reach', 'rest', 'k_lift', 'excl', 'grav', 'mu', 'support', 'N', 'mg')}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('specs', nargs='+', help='Task:seeds, seeds as 40-79 or 0,3,5')
    ap.add_argument('--K', type=int, default=12, help='regions (plan.py --K)')
    ap.add_argument('--chunk', type=int, default=40, help='seeds per batched GPU solve')
    ap.add_argument('--workers', type=int, default=None, help='CPU processes for scene/kin/build')
    ap.add_argument('--res-dir', default=None, help='default: plan.RES_DIR (results/auto)')
    ap.add_argument('--force', action='store_true', help='overwrite existing cache files')
    ap.add_argument('--max-err', type=float, default=1e-2)
    a = ap.parse_args()
    res = a.res_dir or os.path.join(REPO, 'mujodico/docs/handoff_2026-12-01_pop/results/auto'); os.makedirs(res, exist_ok=True)
    t_all = time.perf_counter(); tot = dict(written=0, skipped=0, failed=0)
    for spec in a.specs:
        nm, seeds = parse_spec(spec)
        path = lambda s: os.path.join(res, f'lp_{nm}_{s}_K{a.K}.npz')
        todo = [s for s in seeds if a.force or not os.path.exists(path(s))]
        tot['skipped'] += len(seeds) - len(todo)
        print(f'== {nm}: {len(seeds)} seeds, {len(todo)} to compute ({len(seeds) - len(todo)} already cached)', flush=True)
        if not todo: continue
        t0 = time.perf_counter()
        import multiprocessing as mp, threading
        import lp_ipm as LI
        warm = {}; got = []; cv = threading.Condition(); n_exp = min(len(todo), a.chunk)
        def warm_up():                 # structure as soon as one seed is built, executables once half the seeds are in
            with cv: cv.wait_for(lambda: len(got) >= 1)
            LI.warm(got[:1], struct_only=True)
            with cv: cv.wait_for(lambda: len(got) >= max(1, (n_exp + 1) // 2)); sample = list(got)
            warm.update(LI.warm(sample, n_seeds=n_exp))
        th = threading.Thread(target=warm_up, daemon=True); th.start()
        with mp.get_context('spawn').Pool(a.workers or max(1, min(len(todo), (os.cpu_count() or 4) - 1))) as pool:
            Bs = {}
            for s, B in pool.imap_unordered(_build, [(nm, s, a.K) for s in todo]):
                Bs[s] = B
                if s in todo[:a.chunk]:
                    with cv: got.append(B); cv.notify()
        t_build = time.perf_counter() - t0
        th.join(); t_wait = time.perf_counter() - t0 - t_build
        print(f'  scene/kin/build {t_build:.1f}s; solver warm-up {warm.get("t", float("nan")):.1f}s in parallel '
              f'(est {warm.get("est")} LPs -> nb={warm.get("nb")}, {warm.get("err") or "ok"}), waited {t_wait:.1f}s more', flush=True)
        for c0 in range(0, len(todo), a.chunk):
            chunk = todo[c0:c0 + a.chunk]; t1 = time.perf_counter()
            rs = LI.solve_many([Bs[s] for s in chunk])
            for s, r in zip(chunk, rs):
                err = float(np.nanmax(r['err'])) if np.size(r['err']) else np.inf
                if r['status'] != 'ok' or not np.isfinite(err) or err > a.max_err:
                    tot['failed'] += 1; print(f'  {nm}:{s} NOT written (status {r["status"]}, max err {err:.1e}) -> plan.py uses HiGHS', flush=True)
                    continue
                tmp = path(s) + f'.{os.getpid()}.tmp.npz'
                np.savez(tmp, a=r['a'], slack=r['slack'], solver='lp_ipm', err=r['err'], stage_obj=r['stage_obj'])
                os.replace(tmp, path(s)); tot['written'] += 1
            r0 = rs[0]
            print(f'  seeds {chunk[0]}..{chunk[-1]}: {len(chunk)} seeds, {r0["n_solved"]} new LPs, prep {r0["t_prep"]:.1f}s, '
                  f'solve {r0["t_solve"]:.1f}s ({r0["n_retried"]} retried), {time.perf_counter() - t1:.1f}s total', flush=True)
        print(f'  {nm}: scene/kin/build {t_build:.1f}s (pool), LP total {time.perf_counter() - t0 - t_build:.1f}s', flush=True)
    print(f'done in {time.perf_counter() - t_all:.1f}s: {tot}', flush=True)


if __name__ == '__main__':
    main()
