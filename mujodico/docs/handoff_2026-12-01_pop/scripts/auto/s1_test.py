"""S1 dev test: ALPAS batch on a seed's dumped specs (s1_dump_specs.py) vs the IPOPT reference; then IPOPT finetune.
  python s1_test.py Task:seed [--finetune] [--iters 600]"""
import os, sys, time, pickle, argparse, json
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import alpas_screen as AS

ap = argparse.ArgumentParser(); ap.add_argument('task'); ap.add_argument('--finetune', action='store_true'); ap.add_argument('--iters', type=int, default=AS.MAX_ITERS)
ap.add_argument('--repeat', type=int, default=1)
a = ap.parse_args()
import jax
jax.config.update('jax_default_device', jax.devices('cpu')[0])
import plan as PL, abstract as AB
from scene import Scene, load_task
from kin import Kin
nm, _, sd = a.task.partition(':'); seed = int(sd)
D = pickle.load(open(os.path.join(PL.RES_DIR, 's1', f'specs_{nm}_{seed}.pkl'), 'rb'))
S = Scene(load_task(nm, seed)); S.seed = seed; K_ = Kin(S, 2000); AM = AB.AbstractModel(S, K_); T = D['T']
specs = [dict(on=sp['on'], env=env, pts=sp['pts'], nrm=sp['nrm'], grasp0=sp['grasp0'], objp0=[p for p, _ in sp['npath']]) for sp in D['specs'] for env in sp['envs']]
print('specs', len(specs), 'device', AS._device(), flush=True)
for rep in range(a.repeat):
    t = time.perf_counter(); sols = AS.solve_batch(AM, specs, T, max_iters=a.iters); print(f'batch {rep}: {time.perf_counter() - t:.1f}s', flush=True)
ref = D['ref']; goal = AM.o['goal'][:3]
for j, s in enumerate(sols):
    r = ref[j] if j < len(ref) else None
    print(f'[{j}] ALPAS {s["status"]} it {s["iters"]} pinf {s["pinf"]:.1e} f {s["f"]:.4f} vmax {AS.vmax(s):.2e} goal {np.linalg.norm(s["obj_p"][-1] - goal):.4f}'
          + (f' | IPOPT {r["status"][:12]} it {r["iters"]} {r["wall"]:.0f}s vmax {AS.vmax(r):.2e} goal {np.linalg.norm(r["obj_p"][-1] - goal):.4f}' if r else ''), flush=True)
    worst = sorted(s['viol_by_group'].items(), key=lambda z: -z[1])[:3]; print('     worst', worst, flush=True)
if a.finetune:
    for j, s in enumerate(sols):
        f = AS.finetune(AM, specs[j], s, T, max_iter=1000)
        print(f'[{j}] FINETUNE {f["status"]} it {f["iters"]} {f["ipopt_s"]:.1f}s vmax {AS.vmax(f):.2e} goal {np.linalg.norm(f["obj_p"][-1] - goal):.4f}', flush=True)
