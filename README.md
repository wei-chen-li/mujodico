# MuJoDiCo (Multi-Joint dynamics with Differentiable Contact)

[![PyPI Python Version][pypi-versions-badge]][pypi]
[![PyPI version][pypi-badge]][pypi]

[pypi-versions-badge]: https://img.shields.io/pypi/pyversions/mujodico
[pypi-badge]: https://badge.fury.io/py/mujodico.svg
[pypi]: https://pypi.org/project/mujodico/

This package extends MuJoCo with differentiable contact dynamics and provides trajectory optimization algorithms for contact-rich dynamical systems. Gradients are computed using the implicit function theorem rather than differentiating through the solver rollout.

## Installation

The recommended way to install this package is via [PyPI](https://pypi.org/project/mujodico/):

```sh
pip install mujodico
```

For local development, install from a checkout:

```sh
git clone https://github.com/trustworthyrobotics/mujodico.git
cd mujodico
pip install -e .
```

## Usage

[MuJoDiCo](https://github.com/trustworthyrobotics/mujodico) is a drop-in replacement for [MuJoCo MJX](https://mujoco.readthedocs.io/en/stable/mjx.html) that provides differentiable contact dynamics. You can simply replace `from mujoco import mjx` with `from mujodico import mjx`. For example:

```python
import jax
import jax.numpy as jnp
import mujoco
from mujodico import mjx

model = mujoco.MjModel.from_xml_string(XML)

mjx_model = mjx.put_model(
    model,
    contact_approximation='Hunt-Crossley',
    contact_smoothing=1e-5,
)

def f(x, u):
    nq, nv = mjx_model.nq, mjx_model.nv
    d = mjx.make_data(mjx_model)
    d = d.replace(qpos=x[:nq], qvel=x[nq:nq+nv], act=x[nq+nv:], ctrl=u)
    d = mjx.step(mjx_model, d)
    x_next = jnp.concatenate((d.qpos, d.qvel, d.act))
    return x_next

x = jnp.zeros(mjx_model.nq + mjx_model.nv + mjx_model.na)
u = jnp.zeros(mjx_model.nu)

A, B = jax.jacfwd(f, argnums=(0,1))(x, u)
```

MuJoDiCo computes dynamics Jacobian using the implicit function theorem. Both forward-mode (`jax.jacfwd`) and reverse-mode (`jax.jacrev`) differentiation are supported.

### Contact Modeling

MuJoDiCo provides configurable contact models through two parameters:

* **`contact_approximation`** — specifies the contact model used for the dynamics. `'Hunt-Crossley'` is recommended for most applications.
* **`contact_smoothing`** — adds artificial smoothing to the contact model to make the resulting dynamics **C¹-continuous**.

The `contact_smoothing=κ` parameter controls the amount of regularization. It can be interpreted as applying a force of κ newtons over a distance of 1 meter.

For forward simulation, where differentiability is not required, use `contact_smoothing=0.0`.
For trajectory optimization or other gradient-based methods that require C¹-continuous dynamics, `contact_smoothing=1e-5` is a good starting point, providing smooth dynamics while introducing relatively little unphysical behavior.

### Examples

```sh
python -m mujodico.examples --help
```

### Original LMS baseline and reciprocal-smoothed LPCC

Start with the existing `IpoptLiftedMultipleShooting` method and the original
Hunt–Crossley law. This headless command saves a trajectory animation, geometric
gap and normal-force plots, and independent NLP feasibility diagnostics:

```sh
JAX_ENABLE_X64=1 JAX_PLATFORMS=cpu python -m mujodico.examples.lms_push_box_baseline \
  --iterations 500 --output mujodico/examples/result/original_lms_push_box/default500
```

On seed 0, that run reproduces near-continuous touching during the last second:
the gap is 0.035–0.426 mm while force is 0.542–0.890 N. It reaches the iteration
limit with an NLP residual of 0.109; this observation is not a convergence claim.
The existing LMS transcription scales XML smoothing by 0.001, so its effective
`contact_smoothing` is `2e-5` for this task.

`trajopt.reciprocal_contact_transcription` preserves this smoothing and the
original Hunt–Crossley damping. It lifts each reciprocal smoothed ReLU into
auxiliary complementarity variables. If `l=epsilon/2`, its exact representation is

```text
0 <= a perpendicular to b = a - s + l >= 0
(r - a) * (1 + b/l) - l = 0
```

At feasible points, `r = a + l*l/(b+l) = reciprocal_approx_relu(s, epsilon)`.
For Hunt–Crossley, the two factors use SAP's original smoothing widths,
prediction time scale, and damping coefficient. The complementarity bits select
the linear or reciprocal region; they do not impose zero force at positive gap.
`contact_law='undamped'` removes normal constitutive damping while retaining
the same reciprocal approximation and positive smoothing.

Run the LPCC directly from the saved original LMS states, controls and forces,
without a replacement homotopy baseline:

```sh
JAX_ENABLE_X64=1 JAX_PLATFORMS=cpu python -m mujodico.examples.reciprocal_lpcc_push_box \
  --baseline mujodico/examples/result/original_lms_push_box/default500/trajectory.npz
```

The [corrected formulation and baseline report](reciprocal_lms_lpcc.tex) records
the direct original-trajectory runs. The radius-0.05 LPCC reached integer
optimality with linear residual `1.04e-14`. Its nonlinear proposals were rejected
by the combined MPCC and physical impulse-law checks and still showed
near-contact throughout the final second. No additional separation has been
demonstrated by these runs. All 11 solver/contact-law tests pass.

### Earlier unsmoothed LPCC derivation experiment

`MosekCompliantLMS` implements the undamped, unsmoothed, frictionless compliant
contact formulation in `full_lpec_contact_lms.tex`. It explicitly replaces the
task's Hunt–Crossley contact law for this experiment; the original task and
existing LMS methods are unchanged. The lifted variables are **impulses**
`gamma` (N s), and the contact pair is

```text
h = phi(q) + dt Jn(q) v_next
0 <= gamma  perpendicular to  beta = h + gamma/(dt k) >= 0.
```

`beta` is the second factor from the derivation divided by the positive `dt k`.
Stiffness uses the same `100 * efc_k` as SAP. Joint limits are enforced through
state bounds. Other non-contact constraints and frictional contacts are rejected.

`trajopt.solve_lpcc` linearizes the objective and **all** ordinary constraint
rows about the supplied trajectory, retains every complementarity pair, and
solves the resulting MILP with MOSEK. Each binary selects `gamma = 0` or
`beta = 0`. Big-M values come from interval bounds over the finite trust region
intersected with the original variable bounds. Geometry derivatives include
the change of the contact Jacobian with configuration. An infeasible nominal
trajectory is permitted, but a small trust region may make its LPCC infeasible.

The example generates a matched nonlinear warm start, then uses LPCC solutions
to propose modes for IPOPT branch NLPs with the original nonlinear dynamics.
Only MPCC-feasible, strictly lower-cost branch results are accepted. This is an
experimental finite-radius mode search; it does not provide a general
convergence or B-stationarity certificate. A zero-force inactive contact permits
zero gap, so mode selection alone does not guarantee physical separation.
At a biactive LPCC pair (both factors zero), the example selects the zero-force
branch to permit separation. Branch NLPs start from the current nonlinear
trajectory and retain their best feasible iterate if a later IPOPT step fails.

Install the optional `lpcc` dependencies and configure a MOSEK license. A
headless experiment with JSON diagnostics, trajectories, and contact plots is:

```sh
JAX_ENABLE_X64=1 JAX_PLATFORMS=cpu python -m mujodico.examples.lpcc_push_box \
  --seeds 0 --iterations 1000 --radii 0.01 0.05 0.2 --rounds 2
```

Outputs go to `mujodico/examples/result/lpcc_push_box/`. Existing original LMS
trajectories in that directory are reused as warm starts. The JSON reports
actual and predicted gaps separately, force in newtons, feasibility residuals,
and the objective bound and status of each MILP. The default diagnostic defines
separation as actual gap greater than 1 mm, and weak force as at most 0.1 N.
No separation reward or contact-count penalty is added to the task objective.
MOSEK presolve is disabled: on this shooting model it produced a solution
reported as optimal with a dynamics residual of 1.7e-3; disabling presolve
reduced the independently checked LPCC residual below 1e-10. Returned LPCC
solutions with residual above 1e-6 are rejected regardless of solver status.
The binary formulation follows the [MOSEK complementarity/disjunction
documentation](https://docs.mosek.com/latest/pythonapi/tutorial-djc-optimizer.html).

The [formulation and experiment report](lpcc_push_box_experiment.tex) records
validated runs on seeds 0 and 1. All six MILPs at radii 0.01, 0.05, and 0.2
reached integer optimality, but no nonlinear mode change passed both feasibility
and strict cost improvement. A seed-0 radius-0.5 run returned a time-limited
feasible MILP incumbent whose branch was also rejected. Both matched baselines
already had post-contact separation (34 and 20 stages); the LPCC did not add
separation in these runs. This experiment does **not** establish a fix for the
original smoothed Hunt–Crossley method's weak-force touching behavior.

The solver and contact-law checks can be run with:

```sh
JAX_ENABLE_X64=1 JAX_PLATFORMS=cpu python -m unittest \
  mujodico.trajopt._src.mosek_lpcc_test \
  mujodico.trajopt._src.compliant_contact_test
```

## Versioning

The `major.minor.micro` portion of the version number matches the version of MuJoCo. Optionally, if we release updates to MuJoDiCo that target the same version of MuJoCo, a `.postN` suffix is added, for example `3.15.0.post2` represents the second update to MuJoDiCo for MuJoCo 3.15.0.

## License and Disclaimer

MuJoDiCo is licensed under the Apache License, Version 2.0. You may obtain a copy of the License at https://www.apache.org/licenses/LICENSE-2.0.

This project includes code adapted from [MuJoCo](https://github.com/google-deepmind/mujoco), which is licensed under Apache License, Version 2.0. You may obtain a copy of the License at https://www.apache.org/licenses/LICENSE-2.0.
