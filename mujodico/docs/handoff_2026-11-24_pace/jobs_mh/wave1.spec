# E-B1 (object viscosity diagnostic: true law viscous too) + kappa-only cube control, then E-A1 phase 1 (rounding)
JK  w1.jsonl GripperCubeLift 0:20 SMOOTH_KAPPA=0.01
VJ  w1.jsonl GripperCubeLiftVisc1 0:20 SMOOTH_KAPPA=0.01
VB  w1.jsonl GripperCubeLiftVisc1 0:20
VKJ w1.jsonl GripperCubeLiftVisc1 0:20 CLOSURE_W=0.3 CLOSURE_ELL=0.05 SMOOTH_JV=1 SMOOTH_OV=10 SMOOTH_VMAX=0.3
VJ03 w1.jsonl GripperCubeLiftVisc03 0:20 SMOOTH_KAPPA=0.01
VJ3 w1.jsonl GripperCubeLiftVisc3 0:20 SMOOTH_KAPPA=0.01
RJ  w1.jsonl GripperCubeLift 0:20 ROUND_G=1 ROUND_GJ=1 SMOOTH_KAPPA=0.01
RB  w1.jsonl GripperCubeLift 0:20 ROUND_G=1 ROUND_GJ=1
RJs w1.jsonl GripperCubeLift 0:20 ROUND_G=1 ROUND_GJ=0 SMOOTH_KAPPA=0.01
