"""S1 dev: finetune variants from cached ALPAS solutions.
  python s1_ft.py Task:seed idx,idx '[{"ipopt":{...},"casadi":{...}}, ...]' [--cold]"""
import os, sys, pickle, json, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import alpas_screen as AS
import jax
jax.config.update('jax_default_device', jax.devices('cpu')[0])
import plan as PL, abstract as AB
from scene import Scene, load_task
from kin import Kin
nm, _, sd = sys.argv[1].partition(':'); seed = int(sd); idx = [int(v) for v in sys.argv[2].split(',')]; variants = json.loads(sys.argv[3])
D = pickle.load(open(os.path.join(PL.RES_DIR, 's1', f'specs_{nm}_{seed}.pkl'), 'rb'))
S = Scene(load_task(nm, seed)); S.seed = seed; K_ = Kin(S, 2000); AM = AB.AbstractModel(S, K_); T = D['T']
specs = [dict(on=sp['on'], env=env, pts=sp['pts'], nrm=sp['nrm'], grasp0=sp['grasp0'], objp0=[p for p, _ in sp['npath']]) for sp in D['specs'] for env in sp['envs']]
cp = os.path.join(PL.RES_DIR, 's1', f'alpas_{nm}_{seed}_{os.environ.get("S1_HESS", "exact")}_{AS.MAX_ITERS}.pkl')
if os.path.exists(cp): sols = pickle.load(open(cp, 'rb'))
else:
    sols = AS.solve_batch(AM, specs, T, log=None); pickle.dump(sols, open(cp, 'wb'))
goal = AM.o['goal'][:3]
for var in variants:
    for j in idx:
        t = time.perf_counter()
        if var.get('cold'):
            f = AM.solve(specs[j]['on'], T, max_iter=1000, pts=specs[j]['pts'], nrm=specs[j]['nrm'], env=specs[j]['env'], grasp0=specs[j]['grasp0'], objp0=specs[j]['objp0'],
                         init=dict(ipopt=var.get('ipopt', {}), casadi=var.get('casadi', {})))
            # (cold: standard initial guess; casadi options only via the init path -> use the ALPAS point there)
        else:
            init = dict(sols[j]['_raw']); init['ipopt'] = var.get('ipopt', {});
            if var.get('casadi'): init['casadi'] = var['casadi']
            f = AM.solve(specs[j]['on'], T, max_iter=var.get('max_iter', 1000), pts=specs[j]['pts'], nrm=specs[j]['nrm'], env=specs[j]['env'], grasp0=specs[j]['grasp0'], objp0=specs[j]['objp0'], init=init)
        print(f'{json.dumps(var)} [{j}] alpas vmax {AS.vmax(sols[j]):.1e} -> {f["status"][:14]} it {f["iters"]} {time.perf_counter() - t:.1f}s vmax {AS.vmax(f):.2e} goal {np.linalg.norm(f["obj_p"][-1] - goal):.4f}', flush=True)
