"""dt and dt/2 (contact tc floored, as fine_alg) replays of stored Allegro plans under the honest judge.
usage: robust_alg.py <plans dir> <label> <task> <seeds comma>"""
import os, sys
D, L, TK, SS = sys.argv[1:5]
sys.argv = sys.argv[:1]
exec(open('mujodico/docs/handoff_2026-12-01_pop/scripts/xfer_allegro.py').read().split('def main():')[0])
import tgate_patch, truestep_patch
tgate_patch.enable(0.5e-3, 'true'); truestep_patch.enable()
import bench_tasks as T, mech_tasks, diag_tasks, fix_tasks, r3_tasks, loc_tasks, pace_tasks, tool_tasks, clean_tasks  # noqa
from simtools import sim_true, metric
F = fine_alg(TK, 2); out = []
for s in map(int, SS.split(',')):
    f = os.path.join(D, f'{L}_{TK}_{s}.npz')
    if not os.path.exists(f): continue
    us = np.load(f)['us']; t = T.TASKS[TK](s); tf = F(s)
    a = sim_true(t, us); b = np.asarray(sim_true(tf, np.repeat(us, 2, 0)))[::2]
    mc, mf = metric(t, np.asarray(a)[-1]), metric(t, b[-1])
    out.append((s, mc, mf)); print(f's{s}: {mc:.4f} -> {mf:.4f}' + ('  ROBUST' if mc < .01 and mf < .01 else ('  FRAGILE' if mc < .01 else '')), flush=True)
print(L, TK, 'solved', sum(m < .01 for _, m, _ in out), 'robust', sum(m < .01 and f < .01 for _, m, f in out), 'of', len(out))
