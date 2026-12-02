"""Minimal ctypes binding of IPOPT's C interface (IpStdCInterface.h), using the libipopt (3.14, MUMPS) that ships inside
the casadi 3.8.2 wheel of the venv.  No install needed (cyipopt is not available; casadi Callbacks cannot supply
sparse exact Hessians without symbolic derivatives).

  sol = solve(n, xl, xu, m, gl, gu, jac_rows, jac_cols, hess_rows, hess_cols, f, grad, g, jac, hess, x0, options)
  f(x) -> float, grad(x) -> (n,), g(x) -> (m,), jac(x) -> (nnz_j,) values, hess(x, sigma, lam) -> (nnz_h,) values
  (lower triangle, C indexing).
"""
import ctypes as ct
import os

import numpy as np

_LIB = None


def lib():
  global _LIB
  if _LIB is None:
    import casadi
    path = os.path.join(os.path.dirname(casadi.__file__), 'libipopt.so')
    _LIB = ct.CDLL(path, mode=ct.RTLD_GLOBAL)
    _LIB.CreateIpoptProblem.restype = ct.c_void_p
    _LIB.CreateIpoptProblem.argtypes = [ct.c_int, _DP, _DP, ct.c_int, _DP, _DP, ct.c_int, ct.c_int, ct.c_int,
                                        _F_CB, _G_CB, _GRAD_CB, _JAC_CB, _H_CB]
    _LIB.FreeIpoptProblem.argtypes = [ct.c_void_p]
    _LIB.AddIpoptStrOption.argtypes = [ct.c_void_p, ct.c_char_p, ct.c_char_p]
    _LIB.AddIpoptNumOption.argtypes = [ct.c_void_p, ct.c_char_p, ct.c_double]
    _LIB.AddIpoptIntOption.argtypes = [ct.c_void_p, ct.c_char_p, ct.c_int]
    _LIB.AddIpoptStrOption.restype = _LIB.AddIpoptNumOption.restype = _LIB.AddIpoptIntOption.restype = ct.c_bool
    _LIB.IpoptSolve.restype = ct.c_int
    _LIB.IpoptSolve.argtypes = [ct.c_void_p, _DP, _DP, _DP, _DP, _DP, _DP, ct.c_void_p]
  return _LIB


_DP = ct.POINTER(ct.c_double)
_IP = ct.POINTER(ct.c_int)
_F_CB = ct.CFUNCTYPE(ct.c_bool, ct.c_int, _DP, ct.c_bool, _DP, ct.c_void_p)
_GRAD_CB = ct.CFUNCTYPE(ct.c_bool, ct.c_int, _DP, ct.c_bool, _DP, ct.c_void_p)
_G_CB = ct.CFUNCTYPE(ct.c_bool, ct.c_int, _DP, ct.c_bool, ct.c_int, _DP, ct.c_void_p)
_JAC_CB = ct.CFUNCTYPE(ct.c_bool, ct.c_int, _DP, ct.c_bool, ct.c_int, ct.c_int, _IP, _IP, _DP, ct.c_void_p)
_H_CB = ct.CFUNCTYPE(ct.c_bool, ct.c_int, _DP, ct.c_bool, ct.c_double, ct.c_int, _DP, ct.c_bool, ct.c_int, _IP, _IP,
                     _DP, ct.c_void_p)

STATUS = {0: 'Solve_Succeeded', 1: 'Solved_To_Acceptable_Level', 2: 'Infeasible_Problem_Detected',
          3: 'Search_Direction_Becomes_Too_Small', 4: 'Diverging_Iterates', 5: 'User_Requested_Stop',
          6: 'Feasible_Point_Found', -1: 'Maximum_Iterations_Exceeded', -2: 'Restoration_Failed',
          -3: 'Error_In_Step_Computation', -4: 'Maximum_CpuTime_Exceeded', -5: 'Maximum_WallTime_Exceeded',
          -10: 'Not_Enough_Degrees_Of_Freedom', -11: 'Invalid_Problem_Definition', -12: 'Invalid_Option',
          -13: 'Invalid_Number_Detected', -100: 'Unrecoverable_Exception', -101: 'NonIpopt_Exception_Thrown',
          -102: 'Insufficient_Memory', -199: 'Internal_Error'}


def _arr(p, n):
  return np.ctypeslib.as_array(p, shape=(n,))


def solve(n, xl, xu, m, gl, gu, jr, jc, hr, hc, f, grad, g, jac, hess, x0, options=None):
  L = lib()
  INF = 1e19
  c = lambda a: np.ascontiguousarray(np.clip(np.asarray(a, np.float64), -INF, INF))
  xl, xu, gl, gu = c(xl), c(xu), c(gl), c(gu)
  jr, jc, hr, hc = (np.ascontiguousarray(np.asarray(a, np.int32)) for a in (jr, jc, hr, hc))
  err = []

  def guard(fn):
    def w(*a):
      try:
        return fn(*a)
      except Exception as e:  # never let a Python exception cross the C boundary
        err.append(repr(e))
        return False
    return w

  @guard
  def cb_f(n_, x, new_x, obj, ud):
    v = float(f(_arr(x, n).copy()))
    if not np.isfinite(v):
      return False
    obj[0] = v
    return True

  @guard
  def cb_grad(n_, x, new_x, out, ud):
    _arr(out, n)[:] = grad(_arr(x, n).copy())
    return True

  @guard
  def cb_g(n_, x, new_x, m_, out, ud):
    v = np.asarray(g(_arr(x, n).copy()))
    if not np.all(np.isfinite(v)):
      return False
    _arr(out, m)[:] = v
    return True

  @guard
  def cb_jac(n_, x, new_x, m_, nnz, ir, jcol, vals, ud):
    if not vals:
      _arr(ir, nnz)[:] = jr
      _arr(jcol, nnz)[:] = jc
    else:
      _arr(vals, nnz)[:] = jac(_arr(x, n).copy())
    return True

  @guard
  def cb_h(n_, x, new_x, sigma, m_, lam, new_lam, nnz, ir, jcol, vals, ud):
    if not vals:
      _arr(ir, nnz)[:] = hr
      _arr(jcol, nnz)[:] = hc
    else:
      _arr(vals, nnz)[:] = hess(_arr(x, n).copy(), float(sigma), _arr(lam, m).copy())
    return True

  cbs = (_F_CB(cb_f), _G_CB(cb_g), _GRAD_CB(cb_grad), _JAC_CB(cb_jac), _H_CB(cb_h))
  P = lambda a: a.ctypes.data_as(_DP)
  prob = L.CreateIpoptProblem(n, P(xl), P(xu), m, P(gl), P(gu), len(jr), len(hr), 0, *cbs)
  if not prob:
    raise RuntimeError('CreateIpoptProblem failed')
  try:
    for k, v in (options or {}).items():
      kb = k.encode()
      if isinstance(v, str):
        ok = L.AddIpoptStrOption(prob, kb, v.encode())
      elif isinstance(v, (int, np.integer)) and not isinstance(v, bool):
        ok = L.AddIpoptIntOption(prob, kb, int(v))
      else:
        ok = L.AddIpoptNumOption(prob, kb, float(v))
      if not ok:
        raise ValueError(f'bad IPOPT option {k}={v}')
    x = np.ascontiguousarray(np.asarray(x0, np.float64).copy())
    gout = np.zeros(m)
    obj = np.zeros(1)
    mg, mxl, mxu = np.zeros(m), np.zeros(n), np.zeros(n)
    st = L.IpoptSolve(prob, P(x), P(gout), P(obj), P(mg), P(mxl), P(mxu), None)
  finally:
    L.FreeIpoptProblem(prob)
  return dict(x=x, g=gout, obj=float(obj[0]), lam_g=mg, status=int(st), status_msg=STATUS.get(int(st), str(st)),
              errors=err[:3])
