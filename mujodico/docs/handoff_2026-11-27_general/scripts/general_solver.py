"""Opt-in experiments: goal feasibility, dynamics restoration, contact reach, continuation.

The task cost is unchanged. Auxiliary dynamics controls are equality-constrained
to zero; they only give the IP's elastic restoration access to dynamics defects.
No witness, sampled starts, intermediate goals, or contact sequence is used.
"""
from pathlib import Path
import sys
DOCS = Path(__file__).resolve().parents[2]
for rel in ('handoff_2026-11-23_bench/scripts', 'handoff_2026-11-25_mech/scripts',
            'handoff_2026-11-24_pace/scripts', 'handoff_2026-11-22/scripts',
            'handoff_2026-11-14/followup/scripts'):
    sys.path.insert(0, str(DOCS / rel))

import dataclasses
import numpy as np
import jax
jax.config.update('jax_enable_x64', True)
import jax.numpy as jnp
from mujodico.examples.methods import IppasLiftedMultipleShooting, util
from mujodico.trajopt._src.fatrop_ref import ippas


def fix_initial_inertia():
    """Fixed initial coordinates have no free primal directions to test.

    The reference code instead uses 1/finfo.tiny on those coordinates;
    inside the compiled conditional this produces a false inertia failure.
    Project onto elastic coordinates, retaining identity on fixed ones.
    This is process-local, and is separately ablated from dynamic elastics.
    """
    from mujodico.trajopt._src.fatrop_ref import kkt
    if getattr(kkt._initial_inertia,'_general_fixed',False):
        return
    def initial(sys,V0,pivot_tol):
        def soft(_):
            free=sys.De0>0.
            inv=1./jnp.where(free,sys.De0,1.)
            matrix=jnp.where(free[:,None]&free[None,:],V0,0.)+jnp.diag(inv)
            return kkt._check_reg(matrix,pivot_tol)
        return jax.lax.cond(sys.resto,soft,lambda _:jnp.asarray(True),None)
    initial._general_fixed=True
    kkt._initial_inertia=initial


class RestorationTrustSolver(ippas.IpPasSolver):
    """Cap normalized restoration steps; normal-mode steps are unchanged."""
    def set_scales(self, xscale, wscale, radius):
        self.xscale = jnp.asarray(xscale)
        self.wscale = jnp.asarray(wscale)
        self.resto_radius = float(radius)

    def _cviol(self,c,it,mode):
        # The original implementation assumes every path row is elastic.
        # Honor masks so an established terminal task constraint can stay
        # hard while the physical equations receive restoration elastics.
        r=jnp.asarray(mode,c.c0.dtype);m=self._emask
        return ippas.Rows(c.c0+r*m.c0*(it.p.c0-it.n.c0),c.cd,
                          c.ch+r*m.ch*(it.p.ch-it.n.ch),
                          c.cg+r*m.cg*(it.p.cg-it.n.cg))

    def _line_search(self, S, A, params, delta_w):
        if self.resto_radius > 0:
            norm = jnp.maximum(jnp.max(jnp.abs(S.dir.dx) / self.xscale),
                               jnp.max(jnp.abs(S.dir.dw) / self.wscale))
            factor = jnp.where(S.mode == 1,
                               jnp.minimum(1., self.resto_radius / jnp.maximum(norm, 1e-30)), 1.)
            direction = jax.tree.map(lambda a: factor * a, S.dir)
            S = S._replace(dir=direction)
        return super()._line_search(S, A, params, delta_w)


def state_scales(task):
    """Coordinate scales for temporary defects, independent of task costs."""
    m = task.model
    scale = np.ones(m.nq + m.nv)
    for joint in range(m.njnt):
        q, v = int(m.jnt_qposadr[joint]), m.nq + int(m.jnt_dofadr[joint])
        kind = int(m.jnt_type[joint])
        if kind == 0:
            scale[q:q+3] = .1
        elif kind == 2:
            scale[q] = .1
    return scale



class GeneralOCP:
    def __init__(self, task, *, goal=False, restore=False, radius=1., exact=True,
                 max_iter=400, smoothing_scale=.01, far_field_margin=.01,
                 hessian_rows='all', model_path=False, hold_goal=False,
                 state_bounds=True):
        self.task, self.goal, self.restore = task, goal, restore
        if restore:
            fix_initial_inertia()
        self.lms = IppasLiftedMultipleShooting(
            task, gauss_newton=not exact, max_iter=max_iter,
            smoothing_scale=smoothing_scale, far_field_margin=far_field_margin,
            hessian_rows=hessian_rows,
            match_lookahead=True, velocity_bound=5., state_bounds=state_bounds,
            smoothing_schedule=[dict(smoothing=1., iters=max_iter)],
            best_tol=1e-4, record_trace=True)
        tr, base = self.lms.transcription, self.lms.solver
        self.tr = tr
        nx, nw, N, nu = tr.nx, tr.nw, tr.N, task.model.nu
        self.nx, self.nw, self.nu = nx, nw, nu
        self.ds = state_scales(task)
        self.model_path=bool(model_path)
        self.alpha_index=nx+int(goal) if model_path else None
        self.addx = int(goal)+int(model_path)
        self.addw = nx if restore else 0
        ds = jnp.asarray(self.ds)
        metric_Q = jnp.asarray(getattr(task, 'metric_Q', task.Q))
        qidx = task.quaternion_w_idxs

        def physical(x,w):
            if model_path:
                import model_law
                return model_law.call(tr.dynamics,x[self.alpha_index],x[:nx],w[:nw])
            return tr.dynamics(x[:nx],w[:nw])

        def dynamics(x, w):
            value = physical(x,w)
            if restore:
                value = value+ds*w[nw:]
            if goal:
                value = jnp.concatenate([value, x[nx:nx+1] + 1.])
            if model_path:
                value = jnp.concatenate([value,x[self.alpha_index:self.alpha_index+1]])
            return value

        def eq(x, w, xn=None, eps=None):
            def contact(epsilon):
                if model_path:
                    import model_law
                    return model_law.call(tr.stage_equality,x[self.alpha_index],x[:nx],w[:nw],
                                          None if xn is None else xn[:nx],epsilon)
                return tr.stage_equality(x[:nx],w[:nw],None if xn is None else xn[:nx],epsilon)
            if isinstance(eps, dict):
                import reach_law
                old = reach_law.SPEC.get('weight', jnp.asarray(0.))
                reach_law.SPEC['weight'] = eps['reach']
                try:
                    value = contact(eps['eps'])
                finally:
                    reach_law.SPEC['weight'] = old
            else:
                value = contact(eps)
            return jnp.concatenate([value, w[nw:]]) if restore else value

        def inequality(x, w, prm=None):
            prm = {} if prm is None else prm
            value = base.stage_inequality(x[:nx], w[:nw], {})
            if goal:
                # Clock is fixed by hard dynamics in normal mode. Only the
                # last interval constrains the terminal predicted state.
                last = x[nx] >= N - 1.5
                end = physical(x,w)
                if restore:
                    end = end+ds*w[nw:]
                error = util.state_cost(metric_Q, prm.get('goal', jnp.asarray(task.x_goal)), end, qidx)
                allowance = prm.get('goal_allowance', jnp.asarray(.009))
                # O(1) row at the initial error, unchanged success set.
                normalizer = prm.get('goal_scale', jnp.asarray(1.))
                value = jnp.concatenate([value, jnp.atleast_1d(jnp.where(last, (allowance-error)/normalizer, 1.))])
            return value

        opt = dataclasses.replace(base.opt, resto_relax_initial=False,
                                  resto_handoff_ls_multipliers=True,
                                  bound_relax_factor=0., constr_viol_tol=1e-6)
        self.solver = RestorationTrustSolver(
            horizon=N, nx=nx+self.addx, nw=nw+self.addw,
            stage_cost=lambda x,w,p: base.stage_cost(x[:nx],w[:nw],p),
            terminal_cost=lambda x,p: base.terminal_cost(x[:nx],p),
            dynamics=dynamics, stage_equality=eq, stage_inequality=inequality,
            ineq_lb=np.r_[base._lb, np.zeros(int(goal))],
            ineq_ub=np.r_[base._ub, np.full(int(goal), np.inf)],
            hessian_mode=base.hessian_mode, hessian_rows=base.hessian_rows,
            linear_backend='pas', options=opt,
            equality_param='law', ineq_param='ineq',
            # Every path equality still has an exact identity block.
            eq_identity_cols=np.arange(nu, nw+self.addw),
            check_state=np.r_[task.x_0, np.zeros(self.addx)])
        controlscale = np.maximum(np.ptp(task.model.actuator_ctrlrange, axis=1), .01)
        wscale = np.r_[controlscale, np.ones(nw-nu), np.ones(self.addw)]
        self.solver.set_scales(np.r_[self.ds, np.ones(self.addx)], wscale,
                               radius if restore else 0.)
        if hold_goal:
            if not goal:
                raise ValueError('hold_goal needs an endpoint constraint')
            mask=np.array(self.solver._emask.cg,copy=True)
            mask[:,-1]=0.
            self.solver._emask=self.solver._emask._replace(cg=mask)
            self.solver._n_elastic-=N
        self.eq = jax.jit(jax.vmap(eq, in_axes=(0,0,0,None)))
        self.dyn = jax.jit(jax.vmap(dynamics))
        self.ineq = jax.jit(jax.vmap(inequality, in_axes=(0,0,None)))
        def runtime_rollout(x0,us,eps,reach,realism):
            initial=jnp.r_[x0,jnp.zeros(self.addx)]
            if model_path:
                initial=initial.at[self.alpha_index].set(realism)
            def one(x,u):
                w=jnp.r_[u,jnp.zeros(nw-nu+self.addw)]
                force=-eq(x,w,None,dict(eps=eps,reach=reach))[:nw-nu]
                w=w.at[nu:nw].set(force)
                xn=dynamics(x,w)
                return xn,(xn,w)
            _,(tail,ws)=jax.lax.scan(one,initial,us)
            return jnp.concatenate([initial[None],tail]),ws
        self._runtime_rollout=jax.jit(runtime_rollout)

    def rollout(self,us,sigma=1.,reach=0.,realism=1.):
        x,w=self._runtime_rollout(jnp.asarray(self.task.x_0),jnp.asarray(us),
                                   jnp.asarray(self.tr.contact_smoothing*sigma),
                                   jnp.asarray(reach),jnp.asarray(realism))
        return np.asarray(x),np.asarray(w)

    def params(self, sigma, allowance=.009, goal_scale=1., mu=1e-3, reach=0., realism=1.):
        p = self.lms._params(dict(smoothing=sigma))
        p['x0'] = jnp.r_[p['x0'], jnp.zeros(self.addx)]
        if self.model_path:
            p['x0']=p['x0'].at[self.alpha_index].set(realism)
        p['ineq'] = dict(goal=jnp.asarray(self.task.x_goal),
                         goal_allowance=jnp.asarray(allowance),
                         goal_scale=jnp.asarray(goal_scale))
        p['law'] = dict(eps=p['contact_smoothing'],reach=jnp.asarray(reach))
        p['mu_init'] = jnp.asarray(mu)
        p['mu_min'] = jnp.asarray(min(mu,1e-7))
        p['best_tol'] = jnp.asarray(1e-5)
        p['best_tol_dyn'] = jnp.asarray(1e-5)
        return p

    def initial(self, us=None):
        us = np.zeros((self.tr.N,self.nu)) if us is None else np.asarray(us)
        if us.shape!=(self.tr.N,self.nu):
            raise ValueError('preceding solver phase has incompatible controls')
        if self.model_path:
            import model_law
            xs,cf=model_law.call(self.lms.rollout,jnp.asarray(0.),np.asarray(self.task.x_0),us,1.)
        else:
            xs, cf = self.lms.rollout(np.asarray(self.task.x_0),us,1.)
        return self.augment(xs,np.c_[us,cf])

    def augment(self, xs, ws):
        if self.goal:
            xs = np.c_[xs,np.arange(self.tr.N+1)]
        if self.model_path:
            xs = np.c_[xs,np.zeros(self.tr.N+1)]
        if self.restore:
            ws = np.c_[ws,np.zeros((self.tr.N,self.nx))]
        return xs,ws

    def residuals(self,x,w,p):
        eq = np.asarray(self.eq(jnp.asarray(x[:-1]),jnp.asarray(w),jnp.asarray(x[1:]),p['law']))
        dyn = np.asarray(self.dyn(jnp.asarray(x[:-1]),jnp.asarray(w)))-x[1:]
        inequalities = np.asarray(self.ineq(jnp.asarray(x[:-1]),jnp.asarray(w),p['ineq']))
        aux = np.max(np.abs(w[:,self.nw:]),initial=0.)
        # Report physical defects too: auxiliary controls must not conceal them.
        physical = dyn[:,:self.nx] - (w[:,self.nw:] * self.ds if self.restore else 0.)
        return dict(eq=float(np.max(np.abs(eq),initial=0.)),
                    constraint_force_eq=float(np.max(np.abs(eq[:,:self.nw-self.nu]),initial=0.)),
                    dyn=float(np.max(np.abs(dyn),initial=0.)),
                    physical_dyn=float(np.max(np.abs(physical),initial=0.)),
                    inequality=float(np.max(np.maximum(-inequalities,0.),initial=0.)),
                    auxiliary=float(aux),initial=float(np.max(np.abs(x[0]-np.asarray(p['x0'])))))
