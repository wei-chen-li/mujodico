# Coupled far-field friction ("squeeze at a distance"): design note (2026-11-24)

Status: **design only, nothing implemented or run.** Queued after the closure-cost runs of `HANDOFF_closure.md`.
Goal: put the grasp signal into the smoothed contact *model* instead of the cost, so that the cost stays the task cost and
the change vanishes with the smoothing.

## 1. What the smoothed law does today, and why it gives no grasp signal from far

Per contact i (MJX SAP, `mjx/_src/solver_sap.py`, `solver_sap_util.py`):

- Normal impulse (Hunt–Crossley, smoothed): `gamma_n = dt k d relu_eps1(-phi - tau s(phi0) v_n) relu_eps2(1/d - s v_n)`.
  In the far field (phi > 0) `relu_eps` has the tail `0.25 eps1^2 / (eps1 + phi)`, so a separated contact still pushes,
  with an impulse of order eps^2 / phi.  `s(phi0)` (far-field margin) removes the velocity dependence beyond the margin.
- Friction (lagged, regularized Coulomb): `gamma_t = -mu gamma_n0 soft_normalize(v_t)`, where `gamma_n0` is the normal
  impulse at the lagged (position-only) state, tail included.

So every contact acts **on its own**: its far-field push and its friction capacity depend only on its own gap. A single
distant pad pushes the object away or down, and its friction cannot lift anything without a balancing push. A grasp
needs two opposed contacts at once.  The smoothed law represents that only as the product of two tiny tails, which is
why the objective is flat (|g|/J ~ 1e-4) from the far start and repulsive at sigma 10 (`HANDOFF_bench.md` 5.7).

## 2. The idea

Add, at coarse smoothing only, an extra **pairwise squeeze** between robot contacts on the *same* object that face each
other.  The squeeze is:

- push-only and equal-and-opposite on the two contacts, so for exactly opposed normals the net force on the object is zero
  (no shove from one pad on its own: a contact without an opposed partner gets nothing);
- added to the friction capacity of both contacts, so moving the gripper tangentially (e.g. up) drags the object along
  through friction while the pads are still at a distance;
- a function of positions only (lagged, like `gamma_n0`), which keeps every SAP subproblem convex;
- scaled to zero as the smoothing goes to zero, so the last ladder levels and the true-law judge are unchanged.

This is "virtual larger pads that touch from a distance, but only when they straddle the object".

## 3. Definition

For each free object o, let C_o be the contact-list rows that pair a robot geom with a geom of o (the same set the
closure term uses).  For contacts i, j in C_o with different robot geoms:

```
phi_i     gap of contact i (pair distance)
n_i       contact normal on the object (unit, from the collision frame; object-side sign)
a_i       = l^2 / (l^2 + max(phi_i, 0)^2)            activation (heavy tail, length scale l)
b_i       = smoothstep(phi_i / m)                     0 in contact, 1 beyond m (hand the near field back to the real law)
o_ij      = relu(-n_i . n_j)^p                        opposition (1 for opposed faces, 0 at 90 deg or worse); p = 2
lam_ij    = kappa(eps) * F_o * dt * o_ij * softmin(a_i b_i, a_j b_j)
lam_i     = sum_j lam_ij                               squeeze impulse on contact i
kappa(eps)= kappa0 * clip(eps / eps_ref, 0, 1)         homotopy: 0 at the true law (eps = 0)
F_o       = m_o * |g|                                  object weight (from the model): kappa0 ~ 1 means the squeeze at
                                                       a straddle can just support the object by friction
```

Changes to the contact impulse of contact i (in `SapLaggedContactConstraint.calc_impulse`):

```
gamma[0]      = gamma_n(v_n) + lam_i                   normal: an extra position-only push (constant in v -> convex)
gamma[t]      = -mu (gamma_n0 + lam_i) soft_normalize(v_t)     friction capacity includes the squeeze
```

`lam_i` is computed once per step from the lagged positions (like `gamma_n0`), passed into each contact constraint as a
new field.  In the lifted transcription (LMS: `cf = Phi_eps(x, u)`) it enters automatically, because `Phi_eps` is the
solver's impulse map: both PLF-V stages and the LFDDP linearization see it, and the true law (eps = 0) does not.

Sizes: pairwise over C_o (4 contacts on the gripper tasks, 6 on Allegro): negligible.

## 4. Why this is different from the relaxations that failed

| Earlier relaxation (all negative) | Failure | This design |
|---|---|---|
| Free virtual forces on objects (`vfilqr.py`) | not equal/opposite: juggling, knife-edge stalls | equal and opposite between robot contacts, push-only, no free force on the object |
| Adhesion (equal/opposite pull) | suction from the top, single contact lifts | push-only; needs an opposed partner, so one contact on top gives nothing |
| Per-face candidate forces (`pfilqr.py`) | single-pad corner cheat with mu > 1, collapse at hand-off | opposition weight is 0 for perpendicular faces; no separate force variables to drop: the squeeze fades with eps and with b_i as the pads close, while the real contact force grows |
| Configuration-space smoothing | expectation follows the common shove | no averaging; the squeeze exists only at a straddle |

What it shares with them: it is still a relaxation of the dynamics at coarse levels.  The hand-off risk is smaller
because closing a straddle is a continuous change (b_i -> 0 while the real normal force rises), but it is the main risk.

## 5. What it should do on the old examples (the concern raised for the closure cost)

- Single pusher (PushSphere2d, PushBox2d, knob): no opposed partner, `lam = 0`, **no change**.
- Two-finger planar tasks (FingersSphere2d*): fingers on opposite sides get a squeeze-plus-friction channel at coarse
  levels, which favours pinch-and-carry plans.  This changes the landscape, but only at coarse levels; the cost is
  unchanged and the term is zero at the fine levels.
- Allegro in-hand: fingers on opposite sides keep a friction grip slightly beyond contact at coarse levels, which could
  make lifting a finger (gaiting) look cheaper than it is (friction at a distance).  Watch for plans that "hold" with
  fingers off the object at intermediate levels.
- Implementation detail: like `closure.py`, object detection must cover planar objects (slide/hinge joints) if the
  planar tasks are to see the term at all; the contact normals already come from the collision frame, so planar objects
  need no special direction set.

## 6. Experiments (in order; same conventions as `HANDOFF_closure.md`)

| Id | What | Pass |
|---|---|---|
| F0 | Unit checks: equal/opposite; zero net normal force on the object for opposed contacts; lam = 0 for one contact or for perpendicular faces; friction power <= 0; lam = 0 at eps = 0; SAP still converges (iteration counts vs baseline) | all hold |
| F1 | Gradient probe (as `smooth_probe.py`): CubeLift far / mid / pre-grasp at sigma 1 and 10, kappa0 in {0.3, 1, 3}, l in {2, 5} cm: direction of the single-shooting gradient (toward a straddle? close + lift content?) vs the current law (flat / away) | toward a straddle on 3/3 seeds at far |
| F2 | Relaxed-model plans: `ilqr.py` (lifted law) from hold at sigma 1: does the relaxed plan straddle and lift? Then the same plan under the true law | relaxed plan lifts; true-law plan shows held at the end of the coarse level |
| F3 | PLF-V CubeLift seeds 0-19, best 2 settings from F1/F2 (labels FF*), plan_check on every plan; compare B0 0/19, C30 3/19, K03 7/20 (same seeds) | >= 10/20 valid, held at the end |
| F4 | Old examples: 90-seed gate + AllegroCube/AllegroPen reorientation | gate >= 88/90; no reorientation regression |
| F5 | Close-and-lift window: CubeStack, PegInsert (FULLLAW) seeds 0-4 | any solve (baseline and closure cost: 0) |

Failure classes to look for (plan_check): juggling / drop-and-catch (T5, as the closure-cost solves), plans that hold
the object with the pads off it at a coarse level and lose it at the fine levels (hand-off loss), and SAP slow-downs.

## 7. Implementation sketch

1. `mjx/_src/solver_sap.py`: add a `squeeze` field to `SapLaggedContactConstraint`; use it in `calc_impulse` and
   `calc_impulse_grad` (normal: + lam, constant in v; friction: `gamma_n0 + lam`).
2. Where the contact constraints are built (around line 630-665): compute `lam` for all rows of each object from
   `d._impl.contact` (dist, frame, geom) and the precomputed pair structure (robot geom rows per object, from the contact
   list as in `reach_patch.reach_spec`).  The structure is static; only dist and frame vary.
3. Parameters through the existing smoothing plumbing (`contact_smoothing`, `lookahead_ref` pattern): `kappa0`, `l`,
   `m`, `eps_ref`, `p`.  Default kappa0 = 0 (law unchanged).
4. To avoid touching the package first: a process-local patch (`ffsq_patch.py`, like `fulllaw_patch.py`) that wraps the
   constraint construction, hooked in `plfv.py` by an env var (`FFSQ_K0`), with `IPPAS_EXPORT=''`.

Estimated effort: about half a day to implement F0-F2, then F3 (about 1.5 h on 10 CPU allocations), then F4.
