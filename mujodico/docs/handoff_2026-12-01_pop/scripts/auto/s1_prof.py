import os, sys, time, pickle
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
t0 = time.perf_counter()
import alpas_screen as AS, abstract_jax as AJ
import jax, jax.numpy as jp
print('import', time.perf_counter() - t0, flush=True)
import plan as PL, abstract as AB
from scene import Scene, load_task
from kin import Kin
nm, seed = 'AllegroPenBoardLift20', 0
D = pickle.load(open(os.path.join(PL.RES_DIR, 's1', f'specs_{nm}_{seed}.pkl'), 'rb'))
S = Scene(load_task(nm, seed)); K_ = Kin(S, 2000); AM = AB.AbstractModel(S, K_); T = D['T']
sp = D['specs'][0]; MJ = AJ.AbstractJax(AM, 15)
t = time.perf_counter(); gp = MJ.geom_params(T); p = dict(gp); p.update(MJ.sched_params(sp['on'], sp['envs'][0])); print('params', time.perf_counter() - t, flush=True)
with jax.default_device(AS._device()):
    t = time.perf_counter(); from tap_sos_jax import alpas_fast; s = alpas_fast.AlpasFast(MJ.l, MJ.lf, MJ.g, MJ.h, None, MJ.N, MJ.nx, MJ.nu, jax.tree.map(jp.asarray, p)); print('AlpasFast init', time.perf_counter() - t, flush=True)
    t = time.perf_counter(); MJ.groups(p); print('groups', time.perf_counter() - t, flush=True)
    t = time.perf_counter(); B = AS._Batched(MJ, p); print('_Batched total', time.perf_counter() - t, flush=True)
