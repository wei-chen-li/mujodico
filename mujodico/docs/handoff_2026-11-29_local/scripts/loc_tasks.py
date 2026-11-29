"""Task / planning-model variants for the 2026-11-29 local session (handoff_2026-11-29_local).  Imported by plfv_dump.py
after r3_tasks.

Proposal 1: gravity-axis-free planning object ('Aniso<b>' suffix, PLANNING model only: PLAN_MODEL=..., PLAN_STAGE=2).
  Mechanism it targets: the x100 heavy early stage makes the jaws straddle (stack 7/7) because the cube cannot be shoved, but
  against an immovable cube a straddle has ZERO value (it never lowers the planned cost), so the exploration drifts past it
  and the switch to the true cube loses it (KHCLF: straddle ever 7/7, at end 1/7).  Here the scored objects get viscous
  damping on every free-joint dof EXCEPT world z (b_lin = beta m / dt on x, y; b_rot = beta_rot I / dt on the three
  rotations), with mass and weight unchanged.  Pushing / tumbling / yawing the object on the support needs a large sustained
  force (beta 1000: 5 N -> 2.5 mm/s), but a squeeze-and-lift meets the TRUE weight and inertia along z, so a straddle that
  is closed and raised lowers the planned cost exactly as in the true model.  The implicitfast integrator keeps the
  damping stable.  Other bodies (B, which must stay put) are damped on all six dofs.
  Variants: <Base>Aniso<b> with beta = b (lin) and 10 b (rot) on the moved object.
"""
import numpy as np
import mujoco
import bench_tasks as T
import fix_tasks as FT


def _aniso_damp(m, moved, fixed, beta, beta_rot):
  dt = float(m.opt.timestep)
  for j in range(m.njnt):
    if m.jnt_type[j] != mujoco.mjtJoint.mjJNT_FREE:
      continue
    b = int(m.jnt_bodyid[j]); name = m.body(b).name; da = int(m.jnt_dofadr[j])
    if name not in moved and name not in fixed:
      continue
    mass = float(m.body_mass[b]); I = np.asarray(m.body_inertia[b], float)
    lin_axes = (0, 1) if name in moved else (0, 1, 2)
    for i in lin_axes:
      m.dof_damping[da + i] = beta * mass / dt
    for i in range(3):
      m.dof_damping[da + 3 + i] = beta_rot * I[i] / dt


def aniso(base, b, moved, fixed=(), rot_fac=10.0):
  class _AN(base):
    def __init__(self, seed=0):
      super().__init__(seed)
      _aniso_damp(self.model, moved, fixed, float(b), float(b) * rot_fac)
  _AN.__name__ = _AN.__qualname__ = f'{base.__name__}Aniso{b}'
  _AN.__doc__ = f'{base.__name__}: {moved} damped on x, y, rotations (beta {b}, rot {b * rot_fac}), z free; {fixed} damped on all dofs.'
  return T.register(_AN)


for _b in (100, 1000, 10000):
  for _base in ('GripperCubeStack', 'GripperCubeStackSymH', 'GripperCubeLift', 'GripperCubeCarry'):
    if _base in T.TASKS:
      globals()[f'{_base}Aniso{_b}'] = aniso(T.TASKS[_base], _b, ('cubeA',), ('cubeB',))
  for _base in ('AllegroBarLiftH', 'AllegroBarLift'):
    if _base in T.TASKS:
      globals()[f'{_base}Aniso{_b}'] = aniso(T.TASKS[_base], _b, ('bar',))


# ---------------------------------------------------------------------------------------------------------------------
# 2026-11-29 (user request): capsule stack with B FIXED to the table.
#   A = upright capsule (r 2.5 cm, 8 cm tall, 0.1 kg) on 4 hidden spherical feet (r 4 mm, ring 1.5 cm), as GripperCapsuleLift:
#       pads collide with the capsule (sphere-capsule), the feet with the table and with B's top (sphere-box): no box-box,
#       no edge-on-edge cube contacts.
#   B = 5 cm box, STATIC (no joint; part of the world): it cannot be shoved; its pose leaves the state and the cost.
#   Goal: A standing on B's top centre, A's yaw = its start yaw (the capsule is round: yaw is not a physical goal), at rest.
# Variants: <...>H held goal (clock), <...>Heavy100 / HHeavy100 planning models (capsule mass and inertia x100).
# ---------------------------------------------------------------------------------------------------------------------
import embodiments as E
from embodiments import fmt
import diag_tasks as DT


class GripperCapsuleStackFB(T.BenchTask):
  HORIZON = 90
  DT = 0.05
  FEET_RING = 0.015
  HL = T.CAP_HL

  def __init__(self, seed=0):
    h = T.CUBE_H; hz = T.CAP_R + self.HL
    rng = np.random.default_rng(5000 + seed)   # same seed -> same layout as GripperCubeStack / GripperCapsuleStack
    pa = np.array([0.10 + rng.uniform(-0.03, 0.03), 0.08 + rng.uniform(-0.03, 0.03), hz - 1e-4])
    pb = np.array([-0.08 + rng.uniform(-0.03, 0.03), -0.06 + rng.uniform(-0.03, 0.03), h])
    ya, yb = rng.uniform(-0.5, 0.5, 2)
    c = self.FEET_RING / np.sqrt(2)
    feet = '\n'.join(f'      <geom name="capA_f{i}" type="sphere" size="0.004" pos="{fmt((sx * c, sy * c, -hz + 0.004))}" mass="0" '
                     f'contype="4" conaffinity="0" rgba="0.2 0.2 0.8 0" group="3"/>'
                     for i, (sx, sy) in enumerate(((1, 1), (1, -1), (-1, 1), (-1, -1))))
    qb = T.yaw_quat(yb)
    env = f"""    <geom name="table" type="box" size="0.4 0.4 0.02" pos="0 0 -0.02" rgba="0.55 0.45 0.35 1"
          contype="0" conaffinity="4" friction="0.6"/>
    <body name="cubeA" pos="{fmt(pa)}">
      <freejoint name="cubeA"/>
      <geom name="capA" type="capsule" size="{T.CAP_R} {self.HL}" mass="0.1" rgba="0.85 0.3 0.25 1" contype="0" conaffinity="1" friction="0.8"/>
{feet}
    </body>
    <body name="cubeB" pos="{fmt(pb)}" quat="{fmt(qb)}">
      <geom name="cubeB" type="box" size="{h} {h} {h}" rgba="0.25 0.5 0.85 1" contype="0" conaffinity="4" friction="0.8"/>
      <geom name="cubeB_mark" type="box" size="{h * 0.6} 0.003 0.0005" pos="0 0 {h}" contype="0" conaffinity="0" mass="0" rgba="1 1 1 1"/>
    </body>"""
    ranges = ((-0.3, 0.3), (-0.3, 0.3), (T.PAD_LOW, 0.35), (-1.6, 1.6), (-1.6, 1.6), (-3.2, 3.2))
    m = E.gripper_model(env, wrist_pos=np.zeros(3), ranges=ranges, timestep=self.DT, grip_lo=0.0, pad_x=(0.0,), pad_solref=None,
                        coupled=False)
    x0 = np.zeros(m.nq + m.nv)
    a = T._qpos_adr(m, 'cubeA'); w = T._qpos_adr(m, 'wx')
    x0[a:a + 3] = pa; x0[a + 3:a + 7] = T.yaw_quat(ya)
    x0[w:w + 6] = [0.0, 0.0, 0.15, 0.0, 0.0, 0.0]
    x0[T._qpos_adr(m, 'jl')] = x0[T._qpos_adr(m, 'jr')] = 0.04
    g = x0.copy(); g[a:a + 3] = pb + np.array([0.0, 0.0, h + hz - 1e-4])   # feet on B's top face
    Q = T.pose_Q(m, 'cubeA')
    u_ref = np.concatenate([x0[w:w + 6], [0.04] * (m.nu - 6)])
    R = np.diag([1e-2] * 3 + [1e-3] * 3 + [1e-1] * (m.nu - 6))
    super().__init__(model=m, horizon=self.HORIZON, x_0=x0, x_goal=g, Q=Q, Qf=40 * Q, u_ref=u_ref, R=R, contact_smoothing=0.002)


GripperCapsuleStackFB.__name__ = GripperCapsuleStackFB.__qualname__ = 'GripperCapsuleStackStatic'
GripperCapsuleStackFB.__doc__ = ('Capsule on a STATIC (jointless) cube B.  NOT USED: its lifted-law compile takes > 30 GB (free-B '
                                 'capsule stack: 7 GB); kept for reference.')
GripperCapsuleStackStatic = T.register(GripperCapsuleStackFB)


# 2026-11-29 (replaces the static version): B keeps its free joint (same model / compile path as mech_tasks.GripperCapsuleStack,
# which compiles in 7 GB) but is held fixed by heavy dof damping, and B leaves the COST (Q / metric: capsule A pose only).  A's goal yaw = its start yaw (round capsule).
import mech_tasks as MT


class GripperCapsuleStackFB(MT.GripperCapsuleStack):
  def __init__(self, seed=0):
    super().__init__(seed)
    # B held by heavy viscous damping on its 6 free-joint dofs (mass unchanged: a x1000 mass sank B 5.4 mm into the soft table
    # contact under the true law); 1e5 N s/m: a 20 N shove moves B 0.2 mm/s.  Implicitfast integrator: stable.
    m = self.model; jb = m.joint('cubeB').id; da = int(m.jnt_dofadr[jb])
    m.dof_damping[da:da + 3] = 1e5; m.dof_damping[da + 3:da + 6] = 1e3
    a = T._qpos_adr(m, 'cubeA'); g = np.array(self.x_goal, float); g[a + 3:a + 7] = np.asarray(self.x_0)[a + 3:a + 7]
    object.__setattr__(self, 'x_goal', g)
    Q = T.pose_Q(m, 'cubeA'); object.__setattr__(self, 'Q', Q); object.__setattr__(self, 'Qf', 40 * Q)


GripperCapsuleStackFB.__doc__ = 'Capsule (spherical feet) stacked on cube B held fixed (B dof damping 1e5, out of the cost); 2026-11-29 local.'
GripperCapsuleStackFB = T.register(GripperCapsuleStackFB)
GripperCapsuleStackFBH = DT.hold(GripperCapsuleStackFB)
GripperCapsuleStackFBHeavy100 = FT.heavy(GripperCapsuleStackFB, 100, ('cubeA',))
GripperCapsuleStackFBHHeavy100 = FT.heavy(GripperCapsuleStackFBH, 100, ('cubeA',))
