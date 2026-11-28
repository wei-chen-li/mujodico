"""Resumable IP-PAS solve (HANDOFF_trust_ratio.md section 4.2), without editing the package.

Instead of ending a chunk with status MAX_ITER and patching the state on resume (which is not exact when
the chunk ends inside a restoration phase: `_check_resto` fails the restoration at `S.it >= S.max_iter`),
the loop below *pauses*: it runs the solver's own pass (`body` of `IpPasSolver._solve_impl`, copied) and
skips the step of a pass once the iteration counter has reached `chunk_end` at a clean point
(convergence check done, nothing pending; in the original problem or, by default, in restoration).  Resuming the paused `State` with a larger
`chunk_end` takes exactly the step the uninterrupted loop would have taken next, so

    start(.., chunk_end=a) ; resume(.., chunk_end=b)   ==   start(.., chunk_end=b)

bit for bit (same compiled function for every chunk).  `S.max_iter` stays the hard cap of the whole
excursion (<= the compiled `opt.max_iter`, which sizes the filter).

Iteration counting: after a pause `S.it` equals the number of steps taken.  `solver.solve(max_iter=k)`
takes k + 1 steps (its last check sees it == k), so `chunk_end = k + 1` reproduces it.

usage:
    R = Resumable(lms.solver)
    S = R.start(params, x, w, chunk_end=6, max_iter=100)
    S = R.resume(params, S, chunk_end=11)
    S = R.resume(new_params, S, chunk_end=16, relin=True)   # parameters changed: relinearize, reset filter
    R.paused(S)  -> True while the solve can be resumed
"""
import jax
import jax.numpy as jnp
from mujodico.trajopt._src.fatrop_ref import ippas
from mujodico.trajopt._src.fatrop_ref.ippas import (CONTINUE, USER_STOP, P_NONE, P_INIT, P_SOFT, P_CHECK,
                                                    _bcond, _scond, _sswitch, _swhile)


class Resumable:

  def __init__(self, solver, pause_orig_only=False):
    # pause_orig_only=True: chunks that end inside a restoration phase are extended until it hands back
    # (or fails at S.max_iter).  Default False: pause inside restoration as well (also exact; the
    # checkpoint then reads the restoration iterate), so a restoration that never hands back cannot
    # consume the whole excursion cap.
    self.pause_orig_only = pause_orig_only
    self.sv = solver
    self._loop_c = {}
    self._loop = jax.jit(self._loop_impl)
    self._init = jax.jit(self._init_impl)
    self._relin = jax.jit(self._relin_impl)

  # --- initial state: _solve_impl up to the while loop -------------------------------------------------
  def _init_impl(self, params, x_init, w_init, max_iter):
    sv = self.sv
    # Reuse _solve_impl's construction by running it with the loop disabled is not possible (closure);
    # rebuild the State exactly as _solve_impl does.
    from mujodico.trajopt._src.fatrop_ref.ippas import (Rows, ERows, Iterate, Direction, Refs, AlgState, StepInfo,
                                                        State, _tmap, T_X)
    o = sv.opt
    N, nx, nw, ne, ni = sv.N, sv.nx, sv.nw, sv.ne, sv.ni
    dt = jnp.float64
    x = jnp.asarray(x_init, dt)
    w = jnp.asarray(w_init, dt)
    zero_rows = Rows(jnp.zeros((nx,), dt), jnp.zeros((N, nx), dt), jnp.zeros((N, ne), dt), jnp.zeros((N, ni), dt))
    ones_e = ERows(jnp.ones((nx,), dt), jnp.ones((N, ne), dt), jnp.ones((N, ni), dt))
    zeros_e = _tmap(jnp.zeros_like, ones_e)
    it = Iterate(x, w, jnp.zeros((N, ni), dt), zero_rows, jnp.zeros((N, ni), dt), jnp.zeros((N, ni), dt),
                 ones_e, ones_e, zeros_e, zeros_e, jnp.asarray(params.get('mu_init', o.mu_init), dt))
    zdir = Direction(jnp.zeros_like(x), jnp.zeros_like(w), jnp.zeros((N, ni), dt), zero_rows,
                     jnp.zeros((N, ni), dt), jnp.zeros((N, ni), dt), zeros_e, zeros_e, zeros_e, zeros_e)
    lin = jax.eval_shape(lambda: sv._linearize(it, params))
    lin = _tmap(lambda l: jnp.zeros(l.shape, l.dtype), lin)
    refs = Refs(x, w, it.s, jnp.asarray(0.0, dt), it, lin, zdir, jnp.asarray(0.0, dt), zero_rows)
    alg = AlgState(ls=sv._ls_reset(dt), delta_w_last=jnp.asarray(0.0, dt), mu_initialized=jnp.asarray(False),
                   tiny_step_flag=jnp.asarray(False), acceptable_counter=jnp.asarray(0), stored_it=it,
                   stored_lin=lin, stored_dir=zdir)
    info = StepInfo(jnp.asarray(0.0, dt), jnp.asarray(0.0, dt), jnp.asarray(0), jnp.asarray(T_X),
                    jnp.asarray(0.0, dt), jnp.asarray(0.0, dt))
    return State(status=jnp.asarray(CONTINUE), pending=jnp.asarray(P_INIT), need_lin=jnp.asarray(True),
                 it=jnp.asarray(0), mode=jnp.asarray(0), cur=it, lin=lin, dir=zdir, prev=it, prev_lin=lin,
                 prev_dir=zdir, soft_kind=jnp.asarray(0), info=info, orig=alg, resto=alg, refs=refs,
                 first_resto_iter=jnp.asarray(False), n_resto=jnp.asarray(0),
                 trace=jnp.full((sv._trace_cap, 12), jnp.nan, dt), trace_n=jnp.asarray(0),
                 max_iter=jnp.asarray(max_iter), stats=jnp.zeros((3,), jnp.int64),
                 best_x=x, best_w=w, best_obj=jnp.asarray(jnp.inf, dt))

  # --- the loop -------------------------------------------------------------------------------------------
  def _loop_impl(self, params, S, chunk_end):
    sv = self.sv

    def at_pause(S_):
      ok_mode = (S_.mode == 0) if self.pause_orig_only else True
      return ((S_.status == CONTINUE) & (S_.pending == P_NONE) & ~S_.need_lin & ok_mode &
              (S_.it >= chunk_end))

    def cond(S_):
      return (((S_.status == CONTINUE) | (S_.pending != P_NONE)) & (S_.it < 3 * S_.max_iter + 10) &
              ~at_pause(S_))

    def body(S_):
      it0 = S_.it
      lin = _bcond(S_.need_lin, lambda: sv._linearize(S_.cur, params), lambda: S_.lin)
      fresh = S_.need_lin & (S_.mode == 0)
      S_ = S_._replace(lin=lin, need_lin=jnp.asarray(False),
                       stats=S_.stats.at[2].add(S_.need_lin.astype(jnp.int64)))
      S_ = sv._best_update(S_, lin.obj, lin.c, lin.graw, fresh, params)

      def check(q):
        return _scond(q.mode == 1, sv._check_resto, sv._check_orig, q)

      def soft_then_check(q):
        q = sv._finish_soft(q)
        return _scond(q.pending == P_CHECK, check, lambda r: r, q)

      phase = jnp.where(S_.pending == P_INIT, 0,
                        jnp.where(S_.pending == P_SOFT, 1, jnp.where(S_.pending == P_CHECK, 2, 3)))
      S_ = _sswitch(phase, [sv._init_phase, soft_then_check, check, lambda q: q], S_)
      S_ = _scond((S_.status == CONTINUE) & (S_.pending == P_NONE) & ~S_.need_lin & ~at_pause(S_),
                  lambda q: sv._iteration(q, params), lambda q: q, S_)
      if sv.stop_fn is not None and 'stop_on' in params:
        due = ((params['stop_on'] > 0) & (S_.it > it0) & (S_.mode == 0) & (S_.status == CONTINUE) &
               (S_.it % sv.stop_every == 0))

        def stop_check(q):
          ok = sv.stop_fn(q.cur.x, q.cur.w, params)
          return q._replace(status=jnp.where(ok, USER_STOP, q.status), pending=jnp.where(ok, P_NONE, q.pending),
                            best_x=jnp.where(ok, q.cur.x, q.best_x), best_w=jnp.where(ok, q.cur.w, q.best_w),
                            best_obj=jnp.where(ok, -jnp.inf, q.best_obj))
        S_ = _bcond(due, stop_check, lambda q: q, S_)
      return S_

    return _swhile(cond, body, S)

  def _relin_impl(self, S):
    """Parameters changed: relinearize at the current iterate before the next step and rebuild the
    original problem's filter (theta_min/theta_max are re-initialized from the new problem); duals,
    slacks and barrier are kept."""
    return S._replace(need_lin=jnp.asarray(True), orig=S.orig._replace(ls=self.sv._ls_reset(jnp.float64)))

  # --- public -------------------------------------------------------------------------------------------
  def _run(self, params, S, chunk_end):
    args = (params, S, jnp.asarray(chunk_end))
    key = jax.tree.structure(args), tuple((jnp.shape(l), jnp.result_type(l)) for l in jax.tree.leaves(args))
    fn = self._loop_c.get(key)
    if fn is None:
      opts = ippas.compile_options()
      low = self._loop.lower(*args)
      fn = low.compile(compiler_options=opts) if opts else low.compile()
      self._loop_c[key] = fn
    return fn(*args)

  def start(self, params, x_init, w_init, chunk_end, max_iter=None):
    mi = self.sv.opt.max_iter if max_iter is None else int(max_iter)
    if mi > self.sv.opt.max_iter:
      raise ValueError('max_iter exceeds the compiled IpPasOptions.max_iter')
    S = self._init(params, jnp.asarray(x_init, jnp.float64), jnp.asarray(w_init, jnp.float64), jnp.asarray(mi))
    return self._run(params, S, chunk_end)

  def resume(self, params, S, chunk_end, relin=False):
    if relin:
      S = self._relin(S)
    return self._run(params, S, chunk_end)

  @staticmethod
  def paused(S):
    return int(S.status) == CONTINUE and int(S.pending) == P_NONE
