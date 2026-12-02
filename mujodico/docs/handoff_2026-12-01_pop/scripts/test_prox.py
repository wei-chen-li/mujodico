import os, sys
os.environ['JAX_PLATFORMS'] = 'cpu'; os.environ['IPPAS_EXPORT'] = ''; os.environ['PROX_RHO'] = '10'
P = 'mujodico/docs/handoff_2026-12-01_pop'
os.environ['PROX_US'] = P + '/results/e3/us/R2P0Y_GripperCubeLift_{seed}.npz'
H = 'mujodico/docs'
for dd in ('handoff_2026-11-23_bench/scripts', 'handoff_2026-11-24_pace/scripts', 'handoff_2026-11-22/scripts', 'handoff_2026-11-14/followup/scripts',
           'handoff_2026-11-25_mech/scripts', 'handoff_2026-11-27_diag/scripts', 'handoff_2026-11-28_fixes/scripts', 'handoff_2026-11-28_r3/scripts',
           'handoff_2026-11-29_local/scripts', 'handoff_2026-11-29_pace/scripts', 'handoff_2026-11-29_tools/scripts', 'handoff_2026-11-30_liftstack/scripts',
           'handoff_2026-12-01_pop/scripts'):
    sys.path.insert(0, os.path.join(H, dd))
import numpy as np, jax, jax.numpy as jp
jax.config.update('jax_enable_x64', True)
import bench_tasks as T, mech_tasks, diag_tasks, r2p_tasks, prox_patch
prox_patch.apply()
from simtools import sim_true, metric
from mujodico.examples.methods import transcription_lifted_multiple_shooting as tl
s = 43
t0 = T.TASKS['GripperCubeLift'](s); tk = T.TASKS['GripperCubeLiftClk'](s)
us = np.load(os.environ['PROX_US'].format(seed=s))['us']
X0 = np.asarray(sim_true(t0, us)); Xk = np.asarray(sim_true(tk, us))
m0, mk = t0.model, tk.model
ic = int(mk.jnt_qposadr[mk.joint('clock').id])
q0 = X0[:, :m0.nq]; qk = np.delete(Xk[:, :mk.nq], ic, axis=1)
print('nq', m0.nq, mk.nq, 'max |q diff| (clock removed)', np.abs(q0 - qk).max(), 'metric', metric(t0, X0[-1]), metric(tk, Xk[-1]))
print('clock at k=0,10,50:', Xk[0, ic], Xk[10, ic], Xk[50, ic], 'expected', 0, 10 * mk.opt.timestep, 50 * mk.opt.timestep)
tr = tl.LiftedMultipleShootingTranscription(tk)
p = tr.params; print('params type', type(p).__name__, 'u_prox', None if p.u_prox is None else p.u_prox.shape)
ncf = tr.nw - mk.nu
base = []
for k in (0, 17, 49):
    w = jp.concatenate([jp.asarray(us[k]), jp.zeros(ncf)])
    c_at = float(tr.stage_cost(jp.asarray(Xk[k]), w, p))
    w2 = w.at[6].add(0.005)
    c_off = float(tr.stage_cost(jp.asarray(Xk[k]), w2, p))
    expect = 10 * 0.005 ** 2 * float(tk.R[6, 6])
    st = tl.LiftedMultipleShootingTranscription.__mro__  # noqa
    print(f'k {k}: cost at u_prox {c_at:.6e}; +5 mm jaw: {c_off:.6e}; delta {c_off - c_at:.3e} (prox part {expect:.3e} + task R part)')
# seed swap: update to another seed changes u_prox without a new transcription
t2 = T.TASKS['GripperCubeLiftClk'](44); tr.update(t2)
print('after update seed 44: u_prox matches file', bool(np.allclose(np.asarray(tr.params.u_prox), np.load(os.environ['PROX_US'].format(seed=44))['us'])))
