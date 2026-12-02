# S9: patch-level LP + deterministic conditional rounding (2026-12-02)

Files (new, S9): scripts/auto/lp_round.py (patch-level build, held LP, rounding, target-aware static check),
scripts/auto/auto_e2e_round.py (test driver reusing auto_e2e functions), scripts/auto/s9_bench.sh (gate lanes).
Shared-file hook: abstract.AbstractModel.solve(..., pt_target=None) - optional soft target for contact slot cores in the
object frame, J += w |Ro^T (core - OP) - q_i|^2 on every contact knot; default None = off (no change for other callers).

## Design notes
- SA-1 at patch level is not feasible: worlds S x (P+1) with S x P copies each -> ~4 S^2 P^2 vars per stage
  (cube: S 4, P 369 -> ~8.7M per stage); the GPU block IPM exploits exactly that world structure at K = 12 and cannot take it.
  -> level-0 LP over (slot, patch) pairs (cube 1476 pairs, pen 1000) solved with HiGHS (~70 ms each); conditioning is
  done explicitly by the rounding (fix, remove incompatible pairs, re-solve = the LP of that world).
- Exclusions at patch level need eps = 2 mm + sqrt(2) x patch spacing (5.6-5.9 mm): a patch is a surface cell.
- First probe (lp_round.py CLI): cube s40 8 candidates in 6.6 s (95 LPs), top two = 2-pad pinch near the top edge,
  pen s0 8 candidates in 8.1 s, 3-finger grasps. All roundings balance with zero slack.

## Dev iterations (cube s40, stack s0, pen s0, screwdriver s0; ABS_EXPAND=1, AUTO_WORKERS 1-2; labels S9_dev*)
- v1 (cost = #contacts + 0.05 x reach knot, LP-chosen free slots, soft weights static 100 / NLP 100): cube s40 final 0.027
  in 110 s wall (6 NLP ok / 11); the cheapest roundings are 2-pad pinches that the static check rejects (the rigid partner
  pad on the same jaw cannot clear the face); contacts moved 8-35 mm from the LP points.
- v2 (+ second family 'every slot in contact' via a per-slot -sum a <= -1 row; all roundings static-checked first, primary
  pass first): stronger weights (static 1e4, NLP 1e3 per knot = 'B') pin the pen contacts exactly (0.0 mm) but the pen
  grasp is an END pinch (fingertips on the caps, 160 mm apart) -> transfer 1.8 (baseline 0.004).
- v3 (+ ranking by grasp wrench margin: LP over the fixed contacts, largest t with +-t mg force / +-t mg L torque
  disturbances on every axis balanced): picks 4-contact grasps; NLPs converge fast (pen 5/5 ok, 2-9 s each) but transfer
  pen 0.37-0.44, cube 0.66, stack 3.0, screwdriver nan: the margin prefers contacts at the ends / corners (long lever
  arms); the baseline regions (k-means centroids) sit mid-shaft / mid-face.
- v4 (+ edge clearance: patches within 2 x spacing of a > 60 deg normal turn removed, setting ROUND_EDGE_K): running.
- v4 result: edge filter removes cube edges (369 -> 125 patches) but nothing on the pen / screwdriver (rounded ends turn
  gradually); margin ranking still picks end / corner grasps (pen 0.41, cube 0.097, screwdriver nan).
- v5: + travel cost (activity cost + DIST_W 10 per m of slot travel from its start core: grasp near where the slots are)
  and ranking 'cost_m' (LP cost among roundings with margin >= 0.25 first). Cube s40 now picks face grasps (2 pads on one
  face + 1 opposite), pen 3-finger grasps with 2 fingers mid-shaft. Running devDA (weights 100/100) / devDB (1e4/1e3).
- v5 dev (s40 / s0 seeds): weights 100/100 ('A'): pen s0 0.0030 robust, cube s40 0.046, screwdriver 0.072; weights
  1e4/1e3 ('B'): pen 0.0080 (not robust), cube 0.098, screwdriver 0.026. Contacts stay within ~0.2 mm (pen) to 15-21 mm
  (cube: the pad-pair geometry the LP does not model) of the LP points. Wall 34-130 s per seed.

## Gate (12:20-): settings of the rounding arm = defaults of lp_round / auto_e2e_round
ROUND_TIME_W 0.05, ROUND_DIST_W 10 /m, ROUND_EDGE_K 2 (60 deg), ROUND_RANK cost_m (MARGIN_MIN 0.25), ROUND_FIRST 24,
families min + all (8 each), static target weight 100, NLP soft-target weight 100 per contact knot; driver --cand 8 --try 4
--top 2. Baseline arm = auto_e2e.py --cand 256 --try 4 --top 2 (bench defaults). Both: ABS_EXPAND=1, AUTO_WORKERS=2,
JAX_PLATFORMS=cpu, same code otherwise. Labels: S9_base, S9_round (and S9B_round = weights 1e4 / 1e3).

## Gate run 1 (12:20-13:20 wall clock; labels S9_base, S9_round = soft target 100/100, S9Z_round = no soft target, S9B_round = 1e4/1e3)
CONFOUND: abstract.py ABS_STALL (early stop of non-improving infeasible NLPs) became default during the run -> the base
arm ran mostly without it, the rounding arms with it ('User_Requested_Stop' rows). Rerun with ABS_STALL=1 pinned for
every arm (labels S9S_base, S9SZ_round = no soft target, S9ST_round = soft target 100/100); run-1 numbers kept only as
indicative. Indicative run-1 outcome: static pass rate up (cube 61/128 vs 16/145, stack 60/128 vs 23/514), pen equal
(8/8 robust Z vs 8/8 base, wall 67 vs 163 s median), cube 1/8 solved+robust (Z, s46 0.0078) vs 0/8, screwdriver 1/8 vs
3/8 base (worse), stack 0 all; the soft target (S9_round / S9B) was worse than no target (Z) on pen and cube ->
driver default ROUND_PTW = ROUND_STATIC_W = 0 (LP gives slot assignment, patch normals for the static cone, onset, and
the initial guess via the Kabsch fit + static check; IPOPT moves contacts freely).

## How auto_e2e.py would call it (integration recipe; not applied - auto_e2e.py is not mine)
In main(), replace the block "B = L.build(...) ... prior / joint / sample_grasps / scored" by:
    import lp_round as LR
    B = LR.build_patch(S, K_)                                   # patch-level B: same keys as lp.build (R = one patch each,
                                                                #   EX matrix instead of excl list; + dist, h, eps, size)
    C = LR.candidates(B, 8)[0] + LR.candidates(B, 8, must_all=True)[0]
    C.sort(key=LR.rank_key(B))                                  # LP cost, roundings with grasp margin >= 0.25 first
    scored = [((None, z['slack']), z['c']) for z in C]          # z['c'] = (N, S) patch index from onset, Pn = free
then everything downstream works unchanged on this B (nominal_path / for_sequence / env_schedules / transfer /
batch_xfer.transfer_batch only use len(B['R']), B['k_lift'], B['rest']); pts / nrm per candidate are z['pts'] / z['nrm']
(same as B['R'][c[-1, i]]['c_body'] / ['n']). Static check: the existing rule works (grasp_inputs reads the patch normal);
auto_e2e_round.py additionally checks every rounding up front (16 checks, ~0.3-1 s each) and tries primary passes first
in LP order - that is where the gain in static acceptance is used. Optional: LR.static_grasp_target(AM, on, nrm, q, w)
= static_grasp with a Kabsch initial guess onto the LP core targets q = p + r n (w = 0: no target term; used by the driver).
Soft target in the abstract model: AM.solve(..., pt_target=dict(on=(S,) bool, q=(S, 3) body-frame core targets, w=...))
- HOOK in abstract.py, default None; the gate says leave it off.
No LP cache / GPU needed: build_patch < 0.1 s, candidates 2 x (1.5-8 s) HiGHS on one CPU core.
