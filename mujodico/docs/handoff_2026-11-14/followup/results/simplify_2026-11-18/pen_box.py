"""Min link-box clearance to the ball (cm) along saved true-law trajectories.
usage: pen_box.py <traj_dir> <label> <Task> ..."""
import sys, glob, numpy as np, jax
jax.config.update('jax_enable_x64', True)
sys.path.insert(0, '/storage/ice1/5/3/gchou3/mujodico-dev/mujodico_transfer_2026-11-24/mujodico-main-dev/mujodico/docs/handoff_2026-11-14/followup/scripts')
import hard_tasks
from mujodico.examples.benchmark_ippas import make_task
from mujodico.examples.methods.ippas_lifted_multiple_shooting import clearance_fn
d, lab, tasks = sys.argv[1], sys.argv[2], sys.argv[3:]
F = {}
for T in tasks:
  t = make_task(T, 0); m = t.model; spec = hard_tasks.allegro_clearance_spec(m)
  names = [m.body(m.geom_bodyid[g]).name for g in spec['boxes']]
  f = F.setdefault('f', jax.jit(jax.vmap(clearance_fn(m, spec))))
  mins = []
  for fn in sorted(glob.glob(f'{d}/{lab}_{T}_*.npz'), key=lambda p: int(p.split('_')[-1][:-4])):
    xs = np.load(fn)['xs']; c = np.asarray(f(xs)); k = np.unravel_index(c.argmin(), c.shape)
    mins.append(100 * c.min())
    print(f'{T} seed {fn.split("_")[-1][:-4]}: min {100*c.min():.2f} cm ({names[k[1]]} @ step {k[0]}), x0 {100*c[0].min():.2f}')
  print(f'{T}: worst {min(mins):.2f} cm, median {np.median(mins):.2f} cm')
