"""GCS-SDP planning worker (runs in the planning-through-contact venv, NOT the mujodico venv).

Official code: bernhardpg/planning-through-contact, branch rss24-towards-tight-convex (see NOTES_gcs_sdp.md).
Called by methods/gcs_sdp.py as
    <ptc venv python> -W ignore gcs_sdp_worker.py <in.json> <out.npz>
in.json: dict(slider='box'|'tee', box_w, box_h | tee_scale, tee_com_offset_y, pusher_radius, mu_p, mu_table, mass, c,
              slider_start [x,y,th], slider_goal [x,y,th], pusher_start [x,y], pusher_goal [x,y], rounding_steps,
              max_mosek_solve_time, sample_dt)
out.npz:  t, p_WB (n,2), theta (n,), p_BP (n,2), p_WP (n,2), mode (n,) [0 = no contact, 1+i = FACE_i], f_B (n,2),
          seg_t0, seg_t1, seg_mode, and a json string 'info'.
The planner itself is used unchanged: PlanarPushingPlanner(config).formulate_problem() -> _plan_paths (relaxed GCS
SDP + SamplePaths + SolveConvexRestriction) -> _get_rounded_paths (SNOPT nonlinear rounding from the relaxation's
first row) -> _pick_best_path, i.e. exactly PlanarPushingPlanner.plan_path, split so each stage can be timed.
"""
import json
import sys
import time
import types

# PACE's python has no _tkinter; planning_through_contact.visualize imports tkinter for its 2D viewer only.
if 'tkinter' not in sys.modules:
  try:
    import tkinter  # noqa: F401
  except ImportError:
    _tk = types.ModuleType('tkinter')

    class _Any:
      def __getattr__(self, k): return _Any()
      def __call__(self, *a, **k): return _Any()
    _tk.Tk = _tk.Canvas = _tk.Frame = _tk.Label = _tk.Button = _Any
    _tk.mainloop = lambda *a, **k: None
    sys.modules['tkinter'] = _tk

import matplotlib  # noqa: E402
matplotlib.use('Agg')
import numpy as np  # noqa: E402

from planning_through_contact.experiments.utils import get_default_plan_config, get_default_solver_params  # noqa
from planning_through_contact.geometry.collision_geometry.box_2d import Box2d  # noqa: E402
from planning_through_contact.geometry.collision_geometry.t_pusher_2d import TPusher2d  # noqa: E402
from planning_through_contact.geometry.planar.planar_pose import PlanarPose  # noqa: E402
from planning_through_contact.geometry.planar.planar_pushing_trajectory import FaceContactTrajSegment  # noqa
from planning_through_contact.geometry.rigid_body import RigidBody  # noqa: E402
from planning_through_contact.planning.planar.planar_plan_config import PlanarPushingStartAndGoal  # noqa: E402
from planning_through_contact.planning.planar.planar_pushing_planner import PlanarPushingPlanner  # noqa: E402


def make_tee(scale, com_y):
  """TPusher2d with both boxes scaled by `scale` and the frame origin at `com_y` from the centre of box 1.
  TPusher2d hard-codes com_offset = -0.04285714 (the COM of its default T); we override that property only."""
  class ScaledTee(TPusher2d):
    @property
    def com_offset(self):
      return np.array([0.0, com_y]).reshape((-1, 1))
  return ScaledTee(box_1=Box2d(0.2 * scale, 0.05 * scale), box_2=Box2d(0.05 * scale, 0.15 * scale))


def main():
  cfg = json.load(open(sys.argv[1]))
  out = sys.argv[2]
  t_all = time.perf_counter()
  if cfg['slider'] == 'box':
    geom = Box2d(width=cfg['box_w'], height=cfg['box_h'])
    name = 'box'
  else:
    geom = make_tee(cfg['tee_scale'], cfg['tee_com_offset_y'])
    name = 't_pusher'
  # repo default plan config (create_plans.py: get_default_plan_config(hardware=False)), then our physical values
  config = get_default_plan_config(slider_type='box' if cfg['slider'] == 'box' else 'tee',
                                   pusher_radius=cfg['pusher_radius'])
  dyn = config.dynamics_config
  dyn.slider = RigidBody(name, geom, cfg['mass'])
  dyn.pusher_radius = cfg['pusher_radius']
  dyn.friction_coeff_slider_pusher = cfg['mu_p']
  dyn.friction_coeff_table_slider = cfg['mu_table']
  dyn.integration_constant = cfg['c']
  for k in ('f_max', 'max_contact_radius', 'tau_max', 'ellipsoidal_limit_surface', 'limit_surface_const'):
    dyn.__dict__.pop(k, None)   # cached_property: recompute with the new values
  for k in ('num_knot_points_contact', 'num_knot_points_non_collision', 'time_in_contact', 'time_non_collision'):
    if cfg.get(k) is not None:
      setattr(config, k, cfg[k])
  sp = get_default_solver_params(False, clarabel=False)
  sp.assert_nan_values = False    # debug assertion; drake >= 1.3x no longer binds off-path vertex variables
  sp.rounding_steps = cfg.get('rounding_steps', sp.rounding_steps)
  sp.max_mosek_solve_time = cfg.get('max_mosek_solve_time', sp.max_mosek_solve_time)

  ss, sg = cfg['slider_start'], cfg['slider_goal']
  ps, pg = cfg['pusher_start'], cfg['pusher_goal']
  sag = PlanarPushingStartAndGoal(PlanarPose(*ss), PlanarPose(*sg), PlanarPose(ps[0], ps[1], 0.0),
                                  PlanarPose(pg[0], pg[1], 0.0))
  config.start_and_goal = sag
  info = dict(config=dict(knots_contact=config.num_knot_points_contact,
                          knots_non_collision=config.num_knot_points_non_collision,
                          time_in_contact=config.time_in_contact, time_non_collision=config.time_non_collision,
                          mu_p=dyn.friction_coeff_slider_pusher, mu_table=dyn.friction_coeff_table_slider,
                          c=dyn.integration_constant, mass=dyn.slider.mass, pusher_radius=dyn.pusher_radius,
                          f_max=float(dyn.f_max), tau_max=float(dyn.tau_max),
                          max_contact_radius=float(dyn.max_contact_radius), rounding_steps=sp.rounding_steps,
                          vertices=[np.asarray(v).ravel().tolist() for v in geom.vertices]))

  t0 = time.perf_counter()
  planner = PlanarPushingPlanner(config)
  planner.formulate_problem()
  info['build_s'] = time.perf_counter() - t0
  info['n_vertices'] = len(planner.gcs.Vertices())
  info['n_edges'] = len(planner.gcs.Edges())

  t0 = time.perf_counter()
  rel = planner._solve(sp)
  info['sdp_wall_s'] = time.perf_counter() - t0
  info['relaxed_success'] = bool(rel.is_success())
  try:
    info['sdp_mosek_s'] = float(rel.get_solver_details().optimizer_time)
  except Exception:
    pass
  info['relaxed_cost'] = float(rel.get_optimal_cost()) if rel.is_success() else None
  planner.relaxed_gcs_result = rel
  ok = False
  if rel.is_success():
    t0 = time.perf_counter()
    paths = planner.get_solution_paths(rel, sp)
    info['restriction_wall_s'] = time.perf_counter() - t0
    info['n_rounded_paths'] = 0 if paths is None else len(paths)
    if paths is not None:
      t0 = time.perf_counter()
      feas = planner._get_rounded_paths(sp, paths)
      info['nonlinear_rounding_wall_s'] = time.perf_counter() - t0
      info['n_feasible_rounded'] = 0 if feas is None else len(feas)
      if feas is not None:
        path = planner._pick_best_path(feas)
        info['binary_flows_cost'] = float(path.relaxed_cost)      # convex restriction cost of the chosen path
        info['rounded_cost'] = float(path.rounded_cost)
        info['optimality_gap_pct'] = 100.0 * (info['rounded_cost'] - info['relaxed_cost']) / info['relaxed_cost']
        info['mode_sequence'] = path.get_path_names()
        traj = path.to_traj(rounded=True)
        ok = True
  info['rounding_wall_s'] = info.get('restriction_wall_s', 0.0) + info.get('nonlinear_rounding_wall_s', 0.0)
  info['success_plan'] = ok
  res = dict(info=json.dumps(info))
  if ok:
    dt = cfg.get('sample_dt', 0.01)
    T, PWB, TH, PBP, PWP, MODE, FB = [], [], [], [], [], [], []
    s0, s1, sm = [], [], []
    for seg in traj.traj_segments:
      s0.append(seg.start_time); s1.append(seg.end_time); sm.append(seg.mode.value)
      n = max(2, int(np.ceil((seg.end_time - seg.start_time) / dt)) + 1)
      for t in np.linspace(seg.start_time, seg.end_time, n):
        T.append(t)
        PWB.append(np.asarray(seg.get_p_WB(t)).ravel()[:2])
        TH.append(float(seg.R_WB.eval_theta(t)))
        PBP.append(np.asarray(seg.get_p_BP(t)).ravel()[:2])
        PWP.append(np.asarray(seg.get_p_WP(t)).ravel()[:2])
        MODE.append(seg.mode.value)
        FB.append(np.asarray(seg.get_f_B(t)).ravel()[:2] if isinstance(seg, FaceContactTrajSegment) else np.zeros(2))
    res.update(t=np.array(T), p_WB=np.array(PWB), theta=np.array(TH), p_BP=np.array(PBP), p_WP=np.array(PWP),
               mode=np.array(MODE), f_B=np.array(FB), seg_t0=np.array(s0), seg_t1=np.array(s1), seg_mode=np.array(sm))
  info['worker_wall_s'] = time.perf_counter() - t_all
  res['info'] = json.dumps(info)
  np.savez(out, **res)
  print(json.dumps({k: v for k, v in info.items() if k != 'config'}), flush=True)


if __name__ == '__main__':
  main()
