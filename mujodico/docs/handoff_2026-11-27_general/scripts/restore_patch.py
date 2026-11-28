"""Process-local restoration experiment compatible with the existing PLF-V driver."""
import dataclasses
import copy
import os
import numpy as np
import jax.numpy as jp


def apply():
    from mujodico import trajopt
    from mujodico.trajopt._src import transcriptions as tr
    from mujodico.examples.methods import IppasLiftedMultipleShooting as LMS
    from general_solver import RestorationTrustSolver, fix_initial_inertia
    fix_initial_inertia()
    current=trajopt.lifted_shooting_transcription
    def transcription(mjmodel,*a,**kw):
        f,h,g,bounds=current(mjmodel,*a,**kw)
        marker=kw.get('far_field_margin')
        if marker is None or marker<0:
            return f,h,g,bounds
        nx=mjmodel.nq+mjmodel.nv+mjmodel.na
        nw=len(bounds[0]); scale=np.ones(nx)
        for j in range(mjmodel.njnt):
            q=int(mjmodel.jnt_qposadr[j])
            if int(mjmodel.jnt_type[j])==0:
                scale[q:q+3]=.1
            elif int(mjmodel.jnt_type[j])==2:
                scale[q]=.1
        ds=jp.asarray(scale)
        def dynamics(x,w):
            return f(x,w[:nw])+ds*w[nw:]
        def equality(x,w,x_next=None,contact_smoothing=None):
            return jp.concatenate([h(x,w[:nw],x_next,contact_smoothing),w[nw:]])
        def inequality(x,w):
            return g(x,w[:nw])
        true=getattr(f,'true_step',None)
        if true is not None:
            def true_step(x,u,eps):
                xn,cf=true(x,u,eps)
                return xn,jp.concatenate([cf,jp.zeros(nx)])
            dynamics.true_step=true_step
        dynamics._general_defect_scale=scale
        dynamics._general_original=(f,h,g,bounds)
        return dynamics,equality,inequality,(np.r_[bounds[0],np.full(nx,-np.inf)],
                                               np.r_[bounds[1],np.full(nx,np.inf)])
    trajopt.lifted_shooting_transcription=transcription
    tr.lifted_shooting_transcription=transcription
    original=LMS._make_solver
    def make(self):
        sv=original(self)
        ds=getattr(self.transcription.dynamics,'_general_defect_scale',None)
        if ds is not None:
            sv.__class__=RestorationTrustSolver
            nu=self.task.model.nu if hasattr(self,'task') else self._nu
            model=self.transcription._task.model
            cs=np.maximum(np.ptp(model.actuator_ctrlrange,axis=1),.01)
            sv.opt=dataclasses.replace(sv.opt,resto_relax_initial=False,
                                      resto_handoff_ls_multipliers=True)
            sv.set_scales(ds,np.r_[cs,np.ones(sv.nw-nu)],
                          float(os.environ.get('RESTORE_RADIUS','1')))
        return sv
    LMS._make_solver=make
    # LPEC works in the physical force variables and obtains its reference
    # forces from the unaugmented true-law judge. Auxiliary dynamics controls
    # are identically zero in that problem; remove them from its view.
    import lpec_step,lpec_fast
    for module,name in ((lpec_step,'make_lpec'),(lpec_fast,'make_lpec_fast')):
        factory=getattr(module,name)
        def physical_factory(task,S,truem,lms,_factory=factory):
            original=getattr(lms.transcription.dynamics,'_general_original',None)
            if original is None:
                return _factory(task,S,truem,lms)
            f,h,g,bounds=original
            physical_lms=copy.copy(lms);trans=copy.copy(lms.transcription)
            trans.dynamics=f;trans.stage_equality=h;trans.stage_inequality=g
            trans.w_bounds=bounds;trans.nw=len(bounds[0]);trans.true_step=getattr(f,'true_step',None)
            physical_lms.transcription=trans
            solver=copy.copy(S);solver.trans=trans;solver.ncf=trans.nw-S.nu
            solver.G=S.G[:,:solver.ncf];solver.bmask=S.bmask[:solver.ncf]
            def law(x,u,eps):
                return -h(x,jp.concatenate([u,jp.zeros(solver.ncf)]),None,eps)
            solver.law=law
            return _factory(task,solver,truem,physical_lms)
        setattr(module,name,physical_factory)
    print('GENERAL_RESTORATION: zero-equality dynamics auxiliaries, bounded restoration steps',flush=True)
