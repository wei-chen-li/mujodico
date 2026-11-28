# wave 4 (2026-11-25 11:58): FA-3 normal-only rounding, E-D3 polish, H5 fine-level hand-off, E-A3 chain step g 0.5
RBn   w4.jsonl GripperCubeLift 0:20 ROUND_G=1 ROUND_GJ=1 ROUND_MODE=normal
RJn   w4.jsonl GripperCubeLift 0:20 ROUND_G=1 ROUND_GJ=1 ROUND_MODE=normal SMOOTH_KAPPA=0.01
KJ1P  w4.jsonl GripperCubeLift 0:20 SELECT=robust ROB_ALPHA=0.1 ROB_EXTRA=200 SMOOTH_KAPPA=0.03 -- --from-us /storage/ice1/5/3/gchou3/mujodico-dev/mujodico_transfer_2026-11-24/mujodico-main-dev/mujodico/docs/handoff_2026-11-24_pace/results/closure/plans_kj1/KJ1_GripperCubeLift_{seed}.npz
RBhf  w4.jsonl GripperCubeLift 0:20 -- --from-us /storage/ice1/5/3/gchou3/mujodico-dev/mujodico_transfer_2026-11-24/mujodico-main-dev/mujodico/docs/handoff_2026-11-24_pace/results/mh/handoff_w1/RB_GripperCubeLift_{seed}.npz --lpec-start fine --sig0 0.1
RBa05 w4.jsonl GripperCubeLift 0:20 ROUND_G=0.5 ROUND_GJ=0.5 -- --from-us /storage/ice1/5/3/gchou3/mujodico-dev/mujodico_transfer_2026-11-24/mujodico-main-dev/mujodico/docs/handoff_2026-11-24_pace/results/mh/handoff_w1/RB_GripperCubeLift_{seed}.npz --total-budget 150
