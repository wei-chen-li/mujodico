"""pop_mroot.py with the geo models registered (pop_gen: gen_pinch). Same CLI as pop_mroot.py."""
import os, sys
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path[:0] = [os.path.dirname(HERE), HERE]
import pop_gen  # noqa: F401  (registers gen_pinch)
import pop_mroot, atexit, json


@atexit.register
def _peak():
    try:
        import jax
        st = jax.devices()[0].memory_stats() or {}
        print('PEAK', json.dumps(dict(peak_gb=st.get('peak_bytes_in_use', 0) / 2**30, limit_gb=st.get('bytes_limit', 0) / 2**30)), flush=True)
    except Exception as e: print('PEAK n/a', e)
if __name__ == '__main__': pop_mroot.main()
