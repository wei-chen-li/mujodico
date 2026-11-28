# wave 2a (2026-11-25 11:10): rounding follow-ups, E-D3 robust selection, LPEC speed checks on deterministic CPU
RBs   w2.jsonl GripperCubeLift 0:20 ROUND_G=1 ROUND_GJ=0
RB06  w2.jsonl GripperCubeLift 0:20 ROUND_G=0.6 ROUND_GJ=0.6
RB03  w2.jsonl GripperCubeLift 0:20 ROUND_G=0.3 ROUND_GJ=0.3
RKJ   w2.jsonl GripperCubeLift 0:20 ROUND_G=1 ROUND_GJ=1 CLOSURE_W=0.3 CLOSURE_ELL=0.05 SMOOTH_JV=1 SMOOTH_OV=10 SMOOTH_VMAX=0.3
RBall w2.jsonl GripperCubeLift 0:20 ROUND_G=1 ROUND_GJ=1 ROUND_SCOPE=all
KJ1R  w2.jsonl GripperCubeLift 0:20 SELECT=robust ROB_ALPHA=0.1 ROB_EXTRA=200 CLOSURE_W=0.3 CLOSURE_ELL=0.05 SMOOTH_JV=1 SMOOTH_OV=10 SMOOTH_VMAX=0.3
KJ1f  w2.jsonl GripperCubeLift 0:20 CLOSURE_W=0.3 CLOSURE_ELL=0.05 SMOOTH_JV=1 SMOOTH_OV=10 SMOOTH_VMAX=0.3 -- --lpec-start fine
KJ1p1 w2.jsonl GripperCubeLift 0:20 CLOSURE_W=0.3 CLOSURE_ELL=0.05 SMOOTH_JV=1 SMOOTH_OV=10 SMOOTH_VMAX=0.3 -- --lpec-par 1
