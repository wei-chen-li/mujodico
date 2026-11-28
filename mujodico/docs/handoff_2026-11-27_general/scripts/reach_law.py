"""Bounded, long-reach planning contact law; true-law models are untouched.

All robot/free-object contacts use the same geometry/mass rule. The tail's
length is object diameter; total static artificial normal impulse per object
is bounded by cap * weight * dt (twice that bound at high approach velocity).
Pyramidal edge impulses stay positive, preserving unilateral/friction cones.
This is a forward-law patch with its analytic velocity derivative, not a
surrogate gradient. A runtime homotopy weight multiplies its blend.
"""
import numpy as np
import jax
import jax.numpy as jp
import mujoco
SPEC = {}


def setup(task, cap=1., reach=1.):
    from mujodico import mjx
    from mujodico.mjx._src import solver_sap as SS, constraint, collision_driver
    from mujodico.mjx._src.types import ConstraintType
    from mujodico.examples.methods import transcription_lifted_multiple_shooting as TR
    m = task.model
    mm = mjx.put_model(m, impl='jax', contact_approximation=task.contact_approx,
                       contact_smoothing=task.contact_smoothing)
    dd = jax.jit(mjx.fwd_position)(mm,mjx.make_data(mm,impl=mm.impl))
    geoms = np.asarray(dd._impl.contact.geom)
    actuated = set(int(m.jnt_bodyid[j]) for j in m.actuator_trnid[:,0] if j >= 0)
    free = {int(m.jnt_bodyid[j]):int(m.jnt_bodyid[j]) for j in range(m.njnt)
            if m.jnt_type[j] == mujoco.mjtJoint.mjJNT_FREE}
    def ancestry(b):
        out=[]
        while b:
            out.append(int(b)); b=m.body_parentid[b]
        return out
    objects=[]
    for ga,gb in geoms:
        aa,bb=ancestry(m.geom_bodyid[ga]),ancestry(m.geom_bodyid[gb])
        oa=next((b for b in aa if b in free),None)
        ob=next((b for b in bb if b in free),None)
        if oa is not None and actuated.intersection(bb):
            objects.append((oa,int(ga)))
        elif ob is not None and actuated.intersection(aa):
            objects.append((ob,int(gb)))
        else:
            objects.append((None,None))
    counts={b:sum(o==b for o,g in objects) for b in free}
    amps=[]; lengths=[]
    for b,g in objects:
        if b is None:
            amps.append(0.); lengths.append(.01)
        else:
            size=np.asarray(m.geom_size[g]); pos=size[size>0]
            lengths.append(float(2*np.min(pos)*reach))
            amps.append(float(cap*m.body_subtreemass[b]*np.linalg.norm(m.opt.gravity)*m.opt.timestep/counts[b]))
    SPEC.update(amplitude=np.asarray(amps),length=np.asarray(lengths),weight=jp.asarray(1.),
                near=.002,vs=.05,epsilon_ref=task.contact_smoothing*.01)
    print('REACH_SPEC',dict(contacts=np.flatnonzero(SPEC['amplitude']).tolist(),
                          cap=cap,reach=reach,lengths=lengths,impulse_caps=amps),flush=True)
    if getattr(SS,'_general_reach',False):
        return

    class ReachHC(SS.SapHuntCrossleyNormalContactConstraint):
        amplitude: jax.Array = None
        length: jax.Array = None
        weight: jax.Array = None
        def blend(self):
            t=jp.clip(self.phi0/SPEC['near'],0.,1.)
            return t*t*(3.-2.*t)*self.weight
        def tail(self):
            return self.amplitude*jp.exp(-jp.maximum(self.phi0,0.)/self.length)
        def calc_impulse(self,vc):
            b=self.blend()
            return (1.-b)*super().calc_impulse(vc)+b*self.tail()*(1.-jp.tanh(vc/SPEC['vs']))
        def calc_impulse_grad(self,vc):
            b=self.blend(); t=jp.tanh(vc/SPEC['vs'])
            return (1.-b)*super().calc_impulse_grad(vc)-b*self.tail()*(1.-t*t)/SPEC['vs']

    original=SS.Context._build_constraints
    def build(m,d,cho):
        cons,masks=original(m,d,cho)
        marker=m.opt._impl.contact_far_field_margin
        if marker is None or marker<0:
            return cons,masks
        typ=constraint.make_efc_type(m)
        dim=collision_driver.make_condim(m)
        addr=constraint.make_efc_address(m,dim,typ)
        if len(addr)!=len(SPEC['amplitude']):
            raise ValueError('reach contact topology mismatch')
        out=[]
        for c,mask in zip(cons,masks):
            if type(c) is SS.SapHuntCrossleyNormalContactConstraint:
                amplitude=np.zeros(len(mask)); length=np.ones(len(mask))*.01
                pos={int(r):i for i,r in enumerate(mask)}
                for k,start in enumerate(addr):
                    nr=1 if typ[start]==ConstraintType.CONTACT_FRICTIONLESS else 2*(int(dim[k])-1)
                    for row in range(start,start+nr):
                        if row in pos:
                            amplitude[pos[row]]=SPEC['amplitude'][k]/nr
                            length[pos[row]]=SPEC['length'][k]
                active=jp.asarray(amplitude>0)
                eps=jp.asarray(m.opt._impl.contact_smoothing)
                weight=SPEC['weight']*jp.clip(eps/SPEC['epsilon_ref'],0.,1.)*active
                c=ReachHC(phi0=c.phi0,stiffness=c.stiffness,
                          hunt_crossley_damping=c.hunt_crossley_damping,
                          dt=c.dt,contact_smoothing=c.contact_smoothing,
                          far_field_margin=c.far_field_margin,lookahead_ref=c.lookahead_ref,
                          amplitude=jp.asarray(amplitude),length=jp.asarray(length),weight=weight)
            out.append(c)
        return out,masks
    SS.Context._build_constraints=staticmethod(build)
    SS._general_reach=True
    SPEC['constraint_class']=ReachHC


def validate():
    from mujodico.mjx._src import solver_sap as SS
    phi=jp.asarray([-.002,0.,.001,.003,.01,.04,.1])
    kw=dict(phi0=phi,stiffness=jp.ones_like(phi)*1e4,
            hunt_crossley_damping=jp.ones_like(phi)*10.,dt=.05,
            contact_smoothing=jp.asarray(SPEC['epsilon_ref']),
            far_field_margin=.01,lookahead_ref=SPEC['epsilon_ref'])
    original=SS.SapHuntCrossleyNormalContactConstraint(**kw)
    extended=SPEC['constraint_class'](**kw,amplitude=jp.ones_like(phi)*.01,
                                      length=jp.ones_like(phi)*.04,weight=jp.ones_like(phi))
    velocity=jp.linspace(-.2,.2,phi.size)
    value=np.asarray(extended.calc_impulse(velocity))
    derivative=np.asarray(jax.jacfwd(extended.calc_impulse)(velocity))
    analytic=np.asarray(extended.calc_impulse_grad(velocity))
    np.testing.assert_allclose(derivative,np.diag(analytic),atol=1e-10,rtol=1e-9)
    assert np.all(value>=0.) and np.all(analytic<=1e-10)
    zero=extended.replace(weight=jp.zeros_like(phi))
    np.testing.assert_array_equal(zero.calc_impulse(velocity),original.calc_impulse(velocity))
    np.testing.assert_array_equal(zero.calc_impulse_grad(velocity),original.calc_impulse_grad(velocity))
    assert np.max(np.abs(value-np.asarray(zero.calc_impulse(velocity))))>1e-5
    print('PASS: reach-law impulses nonnegative, SAP Hessian PSD, analytic derivatives match, weight zero exact.',flush=True)


def runtime_weight(fun):
    """Trace the model with a dynamic weight, avoiding recompiles along a homotopy."""
    def wrapped(*args, weight):
        old=SPEC['weight']
        SPEC['weight']=weight
        try:
            return fun(*args)
        finally:
            SPEC['weight']=old
    return wrapped
