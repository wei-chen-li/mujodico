"""Small numerical checks of the experimental formulation before cluster runs."""
import numpy as np
import jax
import jax.numpy as jp
from general_solver import RestorationTrustSolver, fix_initial_inertia
from mujodico.trajopt._src.fatrop_ref import ippas
from ippas_resume import Resumable


def toy(aux):
    if aux:
        fix_initial_inertia()
    n=5
    def dynamics(x,w):
        return x+w[0]+(w[1] if aux else 0.)
    def eq(x,w,xn=None):
        return w[1:] if aux else jp.zeros(0)
    sv=RestorationTrustSolver(horizon=n,nx=1,nw=2 if aux else 1,
        stage_cost=lambda x,w,p:.01*jp.sum(w[:1]**2),
        terminal_cost=lambda x,p:100.*jp.sum((x-1.)**2),
        dynamics=dynamics,stage_equality=eq,
        stage_inequality=lambda x,w:jp.stack([2.+w[0],2.-w[0]]),
        ineq_lb=np.zeros(2),ineq_ub=np.full(2,np.inf),
        options=ippas.IpPasOptions(max_iter=100,tol=1e-7,record_trace=True,
                                   resto_relax_initial=False),
        eq_identity_cols=np.array([1]) if aux else None)
    sv.set_scales(np.ones(1),np.ones(2 if aux else 1),1.)
    p={'x0':jp.zeros(1)}
    x=np.zeros((n+1,1)); w=np.zeros((n,2 if aux else 1))
    S=sv.solve(p,x,w)
    assert np.isfinite(np.asarray(S.cur.x)).all()
    if aux:
        assert np.max(np.abs(np.asarray(S.cur.w)[:,1]))<1e-6
        # Force restoration at an infeasible normal-mode point, and check that
        # its first direction can repair the physical dynamics via v != 0.
        r=Resumable(sv)
        Z=r._init_impl(p,jp.asarray(x),jp.asarray(w),jp.asarray(100))
        Z=Z._replace(cur=Z.cur._replace(x=Z.cur.x.at[2,0].set(.5)))
        lin=sv._linearize(Z.cur,p)
        Z=Z._replace(lin=lin)
        Z=sv._init_phase(Z)
        Z=sv._enter_resto(Z)
        Z=Z._replace(lin=sv._linearize(Z.cur,p))
        Z,A,dw,ok=sv._search_dir(Z,Z.resto)
        if not bool(ok):
            from mujodico.trajopt._src.fatrop_ref import kkt
            sys,red=sv._assemble(Z.cur,Z.lin,Z.mode,Z.refs,jp.asarray(1e-3),False)
            factor=kkt.factor_pas(sys,sv.opt.pivot_tol)
            print('RESTO_DEBUG',dict(mode=int(Z.mode),status=int(Z.status),dw=float(dw),
                                    state=np.asarray(Z.cur.x).tolist(),
                                    finite=[bool(np.isfinite(np.asarray(a)).all()) for a in jax.tree.leaves(sys)],
                                    factor_ok=bool(factor.ok),De0=np.asarray(sys.De0).tolist(),
                                    stage_inertia=bool(kkt._stage_inertia(sys,factor.V[1:],sv.opt.pivot_tol)),
                                    initial_inertia=bool(kkt._initial_inertia(sys,factor.V[0],sv.opt.pivot_tol)),
                                    factor_finite=[bool(np.isfinite(np.asarray(a)).all()) for a in jax.tree.leaves(factor)],
                                    De=np.asarray(sys.De).tolist(),Dii=np.asarray(sys.Dii).tolist(),
                                    V=np.asarray(factor.V).tolist(),
                                    p=[np.asarray(a).tolist() for a in jax.tree.leaves(Z.cur.p)]),flush=True)
        assert bool(ok), 'restoration search direction failed'
        assert np.isfinite(np.asarray(Z.dir.dw)).all()
        # With physical x/u held fixed, v alone cancels every dynamics row;
        # its equality is elastic in restoration and hard in normal mode.
        defect=np.asarray(Z.lin.c.cd)[:,0]
        dv=-defect
        np.testing.assert_allclose(np.asarray(Z.lin.B)[:,0,1]*dv+defect,0.,atol=1e-12)
        sys,_=sv._assemble(Z.cur,Z.lin,Z.mode,Z.refs,jp.asarray(1e-3),False)
        assert np.all(np.asarray(sys.De)>0.), 'auxiliary equality not elastic in restoration'
    return np.asarray(S.cur.x),np.asarray(S.cur.w)[:,0]


def held_goal():
    fix_initial_inertia()
    sv=RestorationTrustSolver(horizon=1,nx=1,nw=2,
        stage_cost=lambda x,w,p:w[0]**2,
        terminal_cost=lambda x,p:jp.asarray(0.),
        dynamics=lambda x,w:x+w[0]+w[1],
        stage_equality=lambda x,w:w[1:],
        stage_inequality=lambda x,w:jp.stack([w[0]+2.,2.-w[0],w[0]+w[1]-1.]),
        ineq_lb=np.zeros(3),ineq_ub=np.full(3,np.inf),
        eq_identity_cols=np.asarray([1]),
        options=ippas.IpPasOptions(max_iter=100,tol=1e-7,resto_relax_initial=False))
    sv.set_scales(np.ones(1),np.ones(2),1.)
    mask=np.array(sv._emask.cg,copy=True);mask[:,-1]=0.
    sv._emask=sv._emask._replace(cg=mask);sv._n_elastic-=1
    p={'x0':jp.zeros(1)}
    x=jp.zeros((2,1));w=jp.zeros((1,2))
    r=Resumable(sv);Z=r._init_impl(p,x,w,jp.asarray(100))
    Z=Z._replace(lin=sv._linearize(Z.cur,p));Z=sv._init_phase(Z)
    Z=sv._enter_resto(Z)
    violation=sv._cviol(Z.lin.c,Z.cur,Z.mode)
    np.testing.assert_allclose(violation.cg[0,-1],Z.lin.c.cg[0,-1],atol=1e-12)
    assert float(jp.abs(violation.cg[0,-1]))>.5, 'endpoint was softened in restoration'
    S=sv.solve(p,x,w)
    assert abs(float(S.cur.w[0,0])-1.)<1e-4
    assert abs(float(S.cur.w[0,1]))<1e-6
    print('PASS: held endpoint stays hard in restoration and recovers the constrained optimum.',flush=True)


if __name__=='__main__':
    a,u=toy(False); b,v=toy(True)
    np.testing.assert_allclose(a,b,atol=2e-5)
    np.testing.assert_allclose(u,v,atol=2e-5)
    print('PASS: zero-defect formulation preserves the original optimum; restoration can repair dynamics.',flush=True)
    held_goal()
