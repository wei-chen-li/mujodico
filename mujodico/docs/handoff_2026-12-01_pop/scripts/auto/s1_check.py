"""S1 check: JAX rows == CasADi rows (per tag group) and JAX initial guess == AM.solve's initial guess, against the LIVE
abstract.py, with and without objR0 (AUTO_ROTINIT).   python s1_check.py Task:seed [spec_index]"""
import os, sys, pickle
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import alpas_screen as AS, abstract_jax as AJ
import jax
jax.config.update('jax_default_device', jax.devices('cpu')[0])
import plan as PL, abstract as AB
from scene import Scene, load_task
from kin import Kin
nm, _, sd = sys.argv[1].partition(':'); seed = int(sd); j = int(sys.argv[2]) if len(sys.argv) > 2 else 0
D = pickle.load(open(os.path.join(PL.RES_DIR, 's1', f'specs_{nm}_{seed}.pkl'), 'rb'))
S = Scene(load_task(nm, seed)); S.seed = seed; K_ = Kin(S, 2000); AM = AB.AbstractModel(S, K_); T = D['T']
print('RBOUND', AB.RBOUND, 'rbound', {g: round(v, 4) for g, v in AM.rbound.items()}, 'rad', {g: round(v, 4) for g, v in AM.rad.items()})
sp = D['specs'][j // 2]; env = sp['envs'][j % 2]; bad = 0
for rot in (False, True):
    spec = dict(on=sp['on'], env=env, pts=sp['pts'], nrm=sp['nrm'], grasp0=sp['grasp0'], objp0=[p for p, _ in sp['npath']], objR0=[R for _, R in sp['npath']] if rot else None)
    MJ = AJ.AbstractJax(AM, sp['on'].shape[0])
    v = MJ.initial_guess(spec['on'], T, pts=spec['pts'], nrm=spec['nrm'], env=env, grasp0=spec['grasp0'], objp0=spec['objp0'], objR0=spec['objR0'])
    r = AM.solve(spec['on'], T, max_iter=0, pts=spec['pts'], nrm=spec['nrm'], env=env, grasp0=spec['grasp0'], objp0=spec['objp0'], objR0=spec['objR0'])
    d = dict(base_p=np.abs(r['base_p'] - v['BP']).max(), base_rv=np.abs(r['base_rv'] - v['BR']).max(), obj_p=np.abs(r['obj_p'] - v['OP']).max(),
             obj_R=max(np.abs(r['obj_R'][k] - __import__('scipy.spatial.transform', fromlist=['Rotation']).Rotation.from_rotvec(v['OR'][k]).as_matrix() @ r['obj_R'][0]).max() for k in range(len(v['OR']))))
    s = AS.solve_batch(AM, [spec], T, max_iters=0, log=None)[0]
    gc, gj = r['viol_by_group'], s['viol_by_group']
    diff = {k: (gc.get(k), gj.get(k)) for k in set(gc) | set(gj) if abs((gc.get(k) or 0) - (gj.get(k) or 0)) > 1e-5}
    print(f'objR0={rot}: init diff {({k: float(f"{x:.1e}") for k, x in d.items()})} | tag groups differing (CasADi, JAX): {diff or "none"}', flush=True)
    bad += bool(diff) or max(d.values()) > 1e-9
print('S1CHECK', 'PASS' if not bad else 'FAIL', flush=True)
