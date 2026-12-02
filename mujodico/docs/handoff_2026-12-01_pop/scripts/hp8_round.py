"""HP8: pop_round.py (unchanged) with the HP8 models registered in-process (also in the spawned MFX workers, which
re-import this file as __mp_main__). HP8_PT=1: E1's push-T cell-graph sampler (pop_round_pt.py) instead of
pop_round's own samplers (use --sampler markov for the generic transition-restricted sampler)."""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import pop_models_hp8 as _H; _H._register_now()
import pop_round as PR
if os.environ.get('HP8_PT') == '1':
    import pop_round_pt  # noqa: replaces PR.candidates / PR.neighbors
if __name__ == '__main__': PR.main()
