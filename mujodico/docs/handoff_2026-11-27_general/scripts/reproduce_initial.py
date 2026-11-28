"""Minimal reproducer for the hard-initial-state restoration inertia check."""
from types import SimpleNamespace
import jax
jax.config.update('jax_enable_x64',True)
import jax.numpy as jp
from general_solver import fix_initial_inertia
from mujodico.trajopt._src.fatrop_ref import kkt
s=SimpleNamespace(De0=jp.zeros(1),resto=jp.asarray(True))
V=jp.asarray([[.8524047279958649]])
old=bool(kkt._initial_inertia(s,V,1e-8))
fix_initial_inertia()
new=bool(kkt._initial_inertia(s,V,1e-8))
print(dict(original=old,repaired=new,expected=True,hard_initial=True),flush=True)
assert new
# Elastic initial rows still test the value Hessian; negative free curvature
# must not be silently accepted by the hard-coordinate projection.
free=SimpleNamespace(De0=jp.ones(1),resto=jp.asarray(True))
assert bool(kkt._initial_inertia(free,V,1e-8))
assert not bool(kkt._initial_inertia(free,jp.asarray([[-2.]]),1e-8))
mixed=SimpleNamespace(De0=jp.asarray([0.,1.]),resto=jp.asarray(True))
assert bool(kkt._initial_inertia(mixed,jp.diag(jp.asarray([-100.,1.])),1e-8))
assert not bool(kkt._initial_inertia(mixed,jp.diag(jp.asarray([1.,-2.])),1e-8))
print('PASS: hard, elastic, and mixed initial-row inertia cases.',flush=True)
