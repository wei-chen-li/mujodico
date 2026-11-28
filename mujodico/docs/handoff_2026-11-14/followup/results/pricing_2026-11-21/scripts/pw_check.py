"""Check the condim-3 copy: frame Jacobians reproduce a normal force of the original model."""
import sys, numpy as np, jax, jax.numpy as jp
sys.argv = ['pw.py', 'PushSphere2d', '0:1', 'chk', '/dev/null']
sys.path.insert(0, '/tmp/claude-1000/-home-gchou-PycharmProjects-mujodico-main-dev-mujodico/7da57dbb-f641-4789-8f6b-60b5faab5041/scratchpad')
import pw as P
from mujodico import mjx
from mujodico.examples.benchmark_ippas import make_task
for name in ['PushSphere2d', 'FingersSphere2dRandomized']:
    t = make_task(name, 0); m = P.PW(t)
    x = jp.asarray(t.x_0)
    d = m.pos(x); fr = np.asarray(d._impl.contact.frame).reshape(m.ncon, 3, 3)
    print(name, 'ncon', m.ncon, 'mu_true', m.mu_true, 'gap', np.round(np.asarray(d._impl.contact.dist), 3))
    print('  normals', np.round(fr[:, 0], 3).tolist())
    # reference: original model, unit force on the normal row
    mo = mjx.put_model(t.model, impl='jax', contact_approximation='conic'); do = mjx.fwd_position(mo, mjx.make_data(mo, impl=mo.impl).replace(qpos=x[:mo.nq]))
    ea = np.asarray(do._impl.contact.efc_address); Jo = np.asarray(do._impl.efc_J)
    J3 = np.asarray(d._impl.efc_J)
    for i in range(m.ncon):
        F = fr[i, 0]            # unit world force along the normal
        w = np.zeros(m.nw); w[m.nu + 3 * i: m.nu + 3 * i + 3] = F
        f = np.einsum('ij,j->i', fr[i], F)
        e = np.array([f[0]/4 + f[1]/2, f[0]/4 - f[1]/2, f[0]/4 + f[2]/2, f[0]/4 - f[2]/2])
        q3 = J3[m.rows[i]:m.rows[i] + 4].T @ e
        dimo = int(np.asarray(do._impl.contact.dim)[i])
        qo = Jo[ea[i]] if dimo == 1 else Jo[ea[i]:ea[i] + 2 * (dimo - 1)].sum(0) / (2 * (dimo - 1))
        print('  contact', i, 'max |Jn3 - Jn0|', float(np.abs(q3 - qo).max()), 'Jn', np.round(q3, 3))
