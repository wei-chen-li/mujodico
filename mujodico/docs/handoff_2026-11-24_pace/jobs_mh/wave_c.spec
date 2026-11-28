# Method C 6.2: unit-consistent smoothness forms (references: KJ1 15/20 = closure + JV1/OV10; CJK 14/20 = kappa 0.01 only)
KJ1ke wc.jsonl GripperCubeLift 0:20 CLOSURE_W=0.3 CLOSURE_ELL=0.05 SMOOTH_KAPPA=0.01 SMOOTH_FORM=ke SMOOTH_OV=10 SMOOTH_VMAX=0.3
KJ1gm wc.jsonl GripperCubeLift 0:20 CLOSURE_W=0.3 CLOSURE_ELL=0.05 SMOOTH_KAPPA=0.01 SMOOTH_FORM=geom SMOOTH_OV=10 SMOOTH_VMAX=0.3
CJKke wc.jsonl GripperCapsuleLift 0:20 SMOOTH_KAPPA=0.01 SMOOTH_FORM=ke
CJKgm wc.jsonl GripperCapsuleLift 0:20 SMOOTH_KAPPA=0.01 SMOOTH_FORM=geom
