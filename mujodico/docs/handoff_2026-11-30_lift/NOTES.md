# NOTES — contact-location lifting (handoff_2026-11-30_lift)

Log of runs: label, seeds, env, outcome.  Plan: HANDOFF_contact_location_lifting.md.

## 2026-11-30 evening

### E1a (partial): loc_patch.py, shift mode — scripts/loc_patch.py, scripts/loc_check.py
- Mechanism: wraps `mjx._src.collision_driver.collision`; offsets of the lifted robot geoms are added to `d.geom_xpos` before
  the colliders and restored after.  `delta` enters through a trace-time context (`loc_patch.offsets`), no nuserdata.
- Check 1 (GripperCubeLiftGrasped s0, 6 contact-active states, CPU f64): stage_equality / dynamics / true_step VALUES
  bit-identical at delta = 0; Jacobians w.r.t. (x, w) equal to <= 2e-14 relative (XLA re-association of the changed graph,
  not exact bit equality).  Patch installed but no context = the original function object path (check 5 holds by construction).
- Check 3: d stage_equality / d delta vs central FD: rel 2.2e-5 (h = 1e-6).  d true_step / d delta: rel 3.4e-2 for every h;
  the SAME test of d true_step / d u with no patch gives 2.6e-2 -> a property of the existing true_step derivative, not the patch.

### E0 runs (2026-11-30 19:20-22:45)
- e0_gripper (CPU job 7443215, 5 procs, MULTS=10,1 NSTART=12 ADAM_IT=40 LBFGS_IT=30): cube lift zero s40/47/56, FS2 pb
  s40-45/47/48, FS2 finals s40/47/56/61; SymH zero s2/3, SHK0 s2-6.  44 rows.  0 passes except cube final s47 x1 (artifact).
- e0_allegro_v2 / e0_spatula_v2 (GPU 7437415 bar+eraser, 7435439 pen+spatula, PLAN=Heavy100; H>=240 at NSTART=8 ADAM_IT=25
  LBFGS_IT=20): bar zero s0, ABRFS s1/4/10; pen PEN20N s0/12; eraser ERT20N s0/1; spatula SSK5 s0/1 (TOOLG=sp_blade).  0 passes.
- Optimizer defect in all these rows: L-BFGS could return a worse last point (negative V_local); fixed afterwards (best iterate).
- Write-up and mechanism: HANDOFF_E0_results.md.
