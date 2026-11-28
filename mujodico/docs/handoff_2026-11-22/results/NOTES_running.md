# Running notes (2026-11-22 session), raw; the summary goes into HANDOFF.md §10

- GPU shared all session with another process (wvcp.py AllegroJarThreadLargeC) plus 2-4 of my own jobs: timings are contended.
- E0a B001 run1: fingers-hard 3/24 true (plan 8, lqr 6); knob B001 2/20 (plan 8, lqr 8), B01 2/20 (plan 12, lqr 12). `e0a_r1.jsonl`, plans `plans/e0a`.
- E0b (`e0b.jsonl`): IP-PAS one-start plans are multi-stroke (fingertip pair make events 2-9), joint limits rarely near at the stall (1/21 failures), stalls at 50-90% progress or still progressing at step 200. Contradicts the single-stroke picture of section 1.2 (prototype plans).
- Unit checks reloc: (c) exact, (b) exact, reverse-mode through SAP OK (FD 1e-8). (a) r_cap = 0 does not reproduce LMS iterates after 30 its (degenerate zero-width cap rows change the IP path) -> stage C uses the plain LMS solver.
- E1a: V stalled median 81 vs solved 20 (mult 1; 4x, n_solved = 3), at mult 0.1: 10.7 vs 12.6. argmax at t = 6-15 (approach) in 20/21; after stall 1/21. -> H1 not supported.
- E1b (rho = 0, c = 10): 1/21 reach (jump-roll < 0.005); share 0.81; 9 clusters/joint; min gap -0.10 m (tunnelling). Guarded (pen_guard 5 mm, c = 3): same picture (`e1_guard.jsonl`). -> H2 false. A stopped (F1).
- E0c (stall-triggered continuation from E0a plans): 6/24 (vs 3/24).
- C1 (true-law acceptance, discovery D 100 its at mu0 1e-3 + <= 250 its in bursts of 20): fingers-hard run1 21/24 (misses 0.0100, 0.0101, 0.0112), median 37 s/seed contended, max smoothing 1.
- E3a: tight SAP (tol 1e-13): B2 resid < 1e-9 where no limit row active, B1 resid <= 7e-7 everywhere, B1 next state = true_step exactly. Default SAP tol 1e-5: residuals up to 0.1-0.4. 21% of sampled B001 plan states have a joint-limit row active (B001 runs without state bounds).
- Later (04:00-06:40): discovery bug (wrapper returns the static start with best_tol + one-phase schedule); recipe R (none + hybrid + disc-mumin 1e-2 + boost) 24/24 fingers-hard x4 incl. deterministic, 3x faster than WVCP S2 on an idle GPU (190 s vs 504 s); projection (TVLQR applied controls) helps pushing tasks (knob 14/20 with ladder from 10, PushBox2d 6/6 x2), hurts fingers-hard (13/24). See HANDOFF section 10.
