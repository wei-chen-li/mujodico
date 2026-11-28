"""F0 unit checks for ffsq_patch (DESIGN_coupled_ff_friction.md section 6): one planning-law step from hand-built states.
usage: IPPAS_EXPORT='' python test_ffsq.py [k0]"""
import os, sys
os.environ.setdefault('JAX_PLATFORMS', 'cpu'); os.environ['IPPAS_EXPORT'] = ''
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, '..', '..', 'handoff_2026-11-22', 'scripts'))
sys.path.insert(0, os.path.join(HERE, '..', '..', 'handoff_2026-11-23_bench', 'scripts'))
import numpy as np, jax, jax.numpy as jp
jax.config.update('jax_enable_x64', True)
import ffsq_patch as FF
FF.apply()
import bench_tasks as T
from reloc_lms import LMS_KW
from mujodico.examples.methods import IppasLiftedMultipleShooting

K0 = float(sys.argv[1]) if len(sys.argv) > 1 else 1.0
t = T.TASKS['GripperCubeLift'](0); m = t.model
adr = lambda j: int(m.jnt_qposadr[m.joint(j).id])
a = adr('cubeA'); va = m.nq + int(m.jnt_dofadr[m.joint('cubeA').id])
names = [m.actuator(i).name for i in range(m.nu)]; off = np.asarray(t.u_offset)
qa = np.array([adr(j) for j in ('wx', 'wy', 'wz', 'wrx', 'wry', 'wrz', 'jl', 'jr')])


def state(dy=0.0, jaw=0.035):
  x = np.array(t.x_0, float); c = x[a:a + 3]; q = x[a + 3:a + 7]; yaw = 2 * np.arctan2(q[3], q[0])
  yaw -= np.round(yaw / (np.pi / 2)) * np.pi / 2
  jy = np.array([-np.sin(yaw), np.cos(yaw)])
  x[adr('wx'):adr('wx') + 2] = c[:2] + dy * jy; x[adr('wz')] = c[2] + 0.035; x[adr('wrz')] = yaw
  x[adr('jl')] = x[adr('jr')] = jaw
  return x, jy


def hold(x, dz=0.0):
  u = x[qa] - off; u[2] += dz
  return np.clip(u, *t.u_bounds)


def lms_for(k0):
  FF.SPEC.clear(); os.environ['FFSQ_K0'] = str(k0)
  return IppasLiftedMultipleShooting(t, **LMS_KW)


cases = [('straddle, hold', 0.0, 0.0, 1.0), ('straddle, wrist up 2 cm', 0.0, 0.02, 1.0),
         ('same side (wrist 6 cm off), hold', 0.06, 0.0, 1.0), ('straddle, wrist up, TRUE law (sig 0)', 0.0, 0.02, 0.0)]
R = {}
for k0 in (0.0, K0):
  lms = lms_for(k0)   # SPEC is read at trace time: run everything for this k0 before switching
  print('spec:', {k: FF.SPEC[k] for k in ('k0', 'npairs', 'eps_ref', 'objects')})
  for name, dy, dz, sig in cases:
    x, jy = state(dy); u = hold(x, dz)[None]
    X, cf = lms.rollout(x, u, sig)
    v = X[1, va:va + 3]
    R[(name, k0)] = (float(v @ np.r_[jy, 0]), float(v[2]), float(np.sum(cf)))
  x, _ = state(0.0); u = hold(x, 0.02)
  f = jax.jit(lambda uu: lms._rollout(jp.asarray(x), uu[None], jp.asarray(lms.transcription.contact_smoothing))[0][1, va + 2])
  g = np.asarray(jax.jacfwd(f)(jp.asarray(u)))
  print(f'  k0 {k0:g}: d(cube v_z)/du at sig 1 =', np.round(g, 4), 'finite', bool(np.isfinite(g).all()))
for name, dy, dz, sig in cases:
  (l0, z0, c0), (l1, z1, c1) = R[(name, 0.0)], R[(name, K0)]
  print(f'{name:40s} cube v_lateral {l0:+.4f} -> {l1:+.4f}   v_z {z0:+.4f} -> {z1:+.4f}   sum impulse {c0:.4f} -> {c1:.4f}')
print('actuators:', names)
