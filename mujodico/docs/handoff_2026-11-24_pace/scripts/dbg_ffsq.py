import os, sys
os.environ['IPPAS_EXPORT'] = ''; os.environ['FFSQ_DEBUG'] = '1'; os.environ['FFSQ_K0'] = '1'
sys.argv = [sys.argv[0], '1']
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
src = open(os.path.join(HERE, 'test_ffsq.py')).read()
src = src.split('cases = [')[0]
exec(src)
lms = lms_for(1.0)
x, jy = state(0.0)
for sig in (1.0, 0.1):
  X, cf = lms.rollout(x, hold(x, 0.02)[None], sig)
  print('sig', sig, 'cube v', np.round(X[1, va:va + 3], 4), 'cf rows (first 16)', np.round(cf[0][:16], 4))
