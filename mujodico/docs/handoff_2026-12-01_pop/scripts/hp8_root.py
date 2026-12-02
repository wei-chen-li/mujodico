"""HP8: pop_root_mpc.py (unchanged) with the HP8 models (pop_models_hp8: push_t5_mj2, push_box_mj2) registered in-process."""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import pop_models_hp8 as _H; _H._register_now()
import pop_root_mpc
if __name__ == '__main__': pop_root_mpc.main()
