"""Single deterministic solve; prints compact progress and saves true-law controls."""
import os
os.environ.setdefault('IPPAS_EXPORT','')
os.environ.setdefault('OPENBLAS_NUM_THREADS','1')
os.environ.setdefault('OMP_NUM_THREADS','1')
import argparse, json, time
from pathlib import Path
from general_solver import GeneralOCP, DOCS
import numpy as np
import jax
import jax.numpy as jp
import bench_tasks, mech_tasks
from mujodico.examples.methods import IppasLiftedMultipleShooting, util
from mujodico.trajopt._src.fatrop_ref import ippas
from ippas_resume import Resumable


def main(prefix=None):
    ap=argparse.ArgumentParser()
    ap.add_argument('task'); ap.add_argument('seed',type=int)
    ap.add_argument('--label',default='pilot'); ap.add_argument('--out',type=Path,required=True)
    ap.add_argument('--goal',choices=['off','fixed','adaptive'],default='off')
    ap.add_argument('--restore',type=int,default=0); ap.add_argument('--radius',type=float,default=1.)
    ap.add_argument('--inertia-fix',type=int,default=0)
    ap.add_argument('--reach',type=float,default=0.); ap.add_argument('--cap',type=float,default=1.)
    ap.add_argument('--adaptive',type=int,default=0); ap.add_argument('--exact',type=int,default=1)
    ap.add_argument('--hessian-rows',choices=['all','dynamics'],default='all')
    ap.add_argument('--select',choices=['residual','feasible-cost'],default='residual')
    ap.add_argument('--model-path',choices=['off','mass','inertia','both'],default='off')
    ap.add_argument('--normal-blur',type=int,default=1)
    ap.add_argument('--hold-goal-restoration',type=int,default=0)
    ap.add_argument('--state-bounds',type=int,default=1)
    ap.add_argument('--auto-start',type=int,default=0)
    ap.add_argument('--admit-initial',type=int,default=0)
    ap.add_argument('--model-error-tol',type=float,default=.1)
    ap.add_argument('--iters',type=int,default=300); ap.add_argument('--stages',type=int,default=8)
    ap.add_argument('--first-iters',type=int,default=0)
    ap.add_argument('--chunk',type=int,default=25); ap.add_argument('--full-law',type=int,default=1)
    ap.add_argument('--smoke',action='store_true')
    args=ap.parse_args(); args.out.mkdir(parents=True,exist_ok=True)
    if args.full_law:
        import fulllaw_patch
        fulllaw_patch.apply()
    task=bench_tasks.TASKS[args.task](args.seed)
    if args.inertia_fix:
        from general_solver import fix_initial_inertia
        fix_initial_inertia()
    import reach_law
    if args.reach:
        reach_law.setup(task,cap=args.cap,reach=args.reach)
        if args.smoke:
            reach_law.validate()
    if args.model_path!='off':
        import model_law
        model_law.setup(task,mode=args.model_path,blur=bool(args.normal_blur))
    started=time.monotonic()
    ocp=GeneralOCP(task,goal=args.goal!='off',restore=bool(args.restore),
                   radius=args.radius,exact=bool(args.exact),max_iter=max(args.iters,args.first_iters)+10,
                   hessian_rows=args.hessian_rows,model_path=args.model_path!='off',
                   hold_goal=bool(args.hold_goal_restoration),state_bounds=bool(args.state_bounds))
    prefix_us=None if prefix is None else prefix['controls']
    xs,ws=(None,None) if args.auto_start else ocp.initial(prefix_us)
    # The judge has no planning marker; it uses the true law, full limits/equalities.
    try:
        judge_device=jax.devices('cpu')[0]
    except RuntimeError:
        judge_device=jax.devices()[0]
    with jax.default_device(judge_device):
        judge=IppasLiftedMultipleShooting(task)
    metric=lambda x:float(util.state_cost(np.asarray(getattr(task,'metric_Q',task.Q)),
                                         np.asarray(task.x_goal),np.asarray(x),task.quaternion_w_idxs))
    initial_us=np.zeros((task.horizon,task.model.nu)) if prefix is None else np.asarray(prefix_us)
    if task.u_bounds is not None:
        initial_us=np.clip(initial_us,*task.u_bounds)
    with jax.default_device(judge_device):
        true_x,_=judge.rollout(np.asarray(task.x_0),initial_us,0.)
    initial_metric=metric(true_x[-1]); best=(initial_metric,initial_us,true_x)
    start_sigma,start_realism=1.,0.
    initial_model_checks=[]
    if args.auto_start:
        levels=[(a,10.**(-3*a)) for a in (0.,.5,.75,.875,.9375,1.)]+[(1.,1e-6)]
        for realism,sigma0 in levels:
            reach0=(1.-realism) if args.reach else 0.
            x0,w0=ocp.rollout(initial_us,sigma0,reach0,realism)
            error=float(np.max(np.abs(x0[:,:ocp.nx]-true_x)/ocp.ds))
            pm=metric(x0[-1,:ocp.nx])
            adequate=(np.isfinite(x0).all() and error<=args.model_error_tol and
                      pm<=max(.009,1.02*initial_metric))
            check=dict(realism=realism,sigma=sigma0,reach=reach0,error=error,
                       plan_metric=pm,adequate=bool(adequate))
            initial_model_checks.append(check)
            print('INITIAL_MODEL '+json.dumps(check),flush=True)
            xs,ws=x0,w0;start_sigma=sigma0;start_realism=realism
            if adequate:
                break
    goal_scale=max(initial_metric,1.)
    initial_allowance=max(.009,(1.05 if args.auto_start else .9)*initial_metric)
    allowance=initial_allowance if args.goal=='adaptive' else .009
    record=dict(label=args.label,task=args.task,seed=args.seed,configuration=vars(args)|{'out':str(args.out)},
                initial_metric=initial_metric,diagnostic_version=2,history=[])
    if args.auto_start:
        record['initial_model_checks']=initial_model_checks
    if prefix is not None:
        record['prefix']=prefix['metadata']
        expected=prefix['metadata']['true_goal']
        if abs(initial_metric-expected)>1e-5:
            raise ValueError(f'preceding solver replay mismatch: {initial_metric} != {expected}')
        with jax.default_device(judge_device):
            zero_x,_=judge.rollout(np.asarray(task.x_0),np.zeros_like(initial_us),0.)
        record['zero_start_metric']=metric(zero_x[-1])
    current=0.; step=1./3.; accepted=False; total_it=0; total_resto=0
    resume=Resumable(ocp.solver)
    accepted_points=[]
    if args.admit_initial:
        p0=ocp.params(start_sigma,allowance,goal_scale,reach=(1.-start_realism) if args.reach else 0.,realism=start_realism)
        initial_residuals=ocp.residuals(xs,ws,p0)
        admitted=(max(initial_residuals[k] for k in ('eq','dyn','inequality','initial'))<=1e-3
                  and (args.goal=='off' or metric(xs[-1,:ocp.nx])<=allowance+1e-4))
        record['initial_admission']=dict(accepted=bool(admitted),residuals=initial_residuals)
        print('INITIAL_ADMISSION '+json.dumps(record['initial_admission']),flush=True)
        if admitted:
            accepted=True
            accepted_points.append((0.,xs.copy(),ws.copy()))
    # Compile/read-outs separately; no callbacks alter the optimizer's objective.
    def inspect(x,w,p,stage,iteration,status,mode):
        nonlocal best
        if not np.isfinite(x).all() or not np.isfinite(w).all():
            return None
        residual=ocp.residuals(x,w,p)
        residual['solver_dyn']=float(np.max(np.abs(np.asarray(S.lin.c.cd)),initial=0.))
        residual['solver_eq']=float(np.max(np.abs(np.asarray(S.lin.c.ch)),initial=0.))
        us=np.asarray(w[:,:ocp.nu])
        control_violation=0.
        if task.u_bounds is not None:
            lower,upper=map(np.asarray,task.u_bounds)
            control_violation=float(np.max(np.maximum(lower-us,us-upper),initial=0.))
            us=np.clip(us,lower,upper)
        with jax.default_device(judge_device):
            tx,_=judge.rollout(np.asarray(task.x_0),us,0.)
        tm=metric(tx[-1])
        pm=metric(x[-1,:ocp.nx])
        replay_defect=float(np.max(np.abs(tx-x[:,:ocp.nx])/ocp.ds))
        item=dict(stage=stage,iteration=iteration,status=status,mode=mode,
                  sigma=float(p['contact_smoothing']/ocp.tr.contact_smoothing),
                  reach_weight=float(p['law']['reach']),allowance=float(p['ineq']['goal_allowance']),
                  realism=(float(x[0,ocp.alpha_index]) if ocp.model_path else 1.),
                  plan_metric=pm,true_metric=tm,replay_mismatch=replay_defect,
                  raw_control_violation=control_violation,
                  residuals=residual,elapsed=time.monotonic()-started)
        if args.select=='feasible-cost':
            item['original_cost']=ocp.lms.objective(x[:,:ocp.nx],w[:,:ocp.nw])
        print(json.dumps(item),flush=True)
        record['history'].append(item)
        if np.isfinite(tm) and tm<best[0]:
            best=(tm,us.copy(),tx.copy())
            np.savez_compressed(args.out/f'{args.label}_{args.task}_{args.seed}_best.npz',
                                us=best[1],xs=best[2],metric=best[0])
        return item
    for stage in range(args.stages):
        if args.adaptive:
            target=current if not accepted else min(1.,current+step)
        else:
            target=min(stage/3.,1.)
        sigma=start_sigma*10.**(-3.*target)
        realism=start_realism+(1.-start_realism)*target
        rw=(1.-start_realism)*(1.-target) if args.reach else 0.
        if args.goal=='adaptive':
            allowance=float(np.exp((1.-target)*np.log(initial_allowance)+target*np.log(.009)))
        p=ocp.params(sigma,allowance,goal_scale,mu=max(1e-6,1e-3*sigma),reach=rw,realism=realism)
        trial_x,trial_w=xs,ws
        if args.adaptive and len(accepted_points)>=2 and target>current:
            a0,x0,w0=accepted_points[-2]; a1,x1,w1=accepted_points[-1]
            if a1-a0>1e-8:
                ratio=(target-a1)/(a1-a0)
                dx=ratio*(x1-x0); dw=ratio*(w1-w0)
                magnitude=max(np.max(np.abs(dx[:,:ocp.nx])/ocp.ds),1.)
                trial_x=x1+dx/magnitude; trial_w=w1+dw/magnitude
                bounds=task.model.actuator_ctrlrange
                trial_w[:,:ocp.nu]=np.clip(trial_w[:,:ocp.nu],bounds[:,0],bounds[:,1])
        if ocp.model_path:
            trial_x=trial_x.copy();trial_x[:,ocp.alpha_index]=realism
        predicted=ocp.residuals(trial_x,trial_w,p)
        print('CONTINUATION '+json.dumps(dict(stage=stage,current=current,target=target,
                                               step=step,predictor_residuals=predicted)),flush=True)
        if args.smoke:
            print('SMOKE_DIMS',ocp.solver.nx,ocp.solver.nw,ocp.solver.ne,ocp.solver.ni,flush=True)
            print('SMOKE_INITIAL',ocp.residuals(xs,ws,p),flush=True)
        stage_iters=args.first_iters if stage==0 and args.first_iters else args.iters
        chunk=min(args.chunk,stage_iters)
        S=resume.start(p,trial_x,trial_w,chunk_end=chunk,max_iter=stage_iters)
        chosen=None; chosen_rank=(np.inf,np.inf)
        if args.admit_initial>=2:
            pv=max(predicted[k] for k in ('eq','dyn','inequality','initial'))
            pm=metric(trial_x[-1,:ocp.nx])
            if pv<=1e-3 and (args.goal=='off' or pm<=allowance+1e-4):
                cost=ocp.lms.objective(trial_x[:,:ocp.nx],trial_w[:,:ocp.nw])
                chosen=(trial_x.copy(),trial_w.copy(),dict(plan_metric=pm,original_cost=cost))
                chosen_rank=((0. if pv<=1e-4 else pv),cost) if args.select=='feasible-cost' else (pv,pm)
                record['history'].append(dict(event='predictor-admitted',stage=stage,target=target,residuals=predicted))
        previous_mode=0; entered=returned=0
        while True:
            x=np.asarray(S.cur.x); w=np.asarray(S.cur.w)
            mode=int(S.mode); entered+=int(previous_mode==0 and mode==1)
            returned+=int(previous_mode==1 and mode==0); previous_mode=mode
            status=ippas.STATUS_NAMES.get(int(S.status),str(int(S.status)))
            item=inspect(x,w,p,stage,int(S.it),status,mode)
            if item is not None:
                rr=item['residuals']
                violation=max(rr['eq'],rr['dyn'],rr['inequality'],rr['initial'])
                rank=((0. if violation<=1e-4 else violation),item['original_cost']) if args.select=='feasible-cost' else (violation,item['plan_metric'])
                if mode==0 and rank<chosen_rank:
                    chosen=(x.copy(),w.copy(),item); chosen_rank=rank
            if best[0]<.01 or args.smoke or not resume.paused(S) or int(S.it)>=stage_iters:
                break
            chunk=min(stage_iters,chunk+args.chunk)
            S=resume.resume(p,S,chunk_end=chunk)
        total_it+=int(S.it); total_resto+=int(S.n_resto)
        if chosen is None:
            passed=False
        else:
            cx,cw,ci=chosen
            passed=(chosen_rank[0]<=1e-3 and
                    (args.goal=='off' or ci['plan_metric']<=allowance+1e-4))
        record['history'].append(dict(event='stage-end',stage=stage,target=target,
                                      accepted=passed,restorations=int(S.n_resto),
                                      observed_entries=entered,observed_returns=returned))
        if chosen is not None and (passed or not accepted or not args.adaptive):
            xs,ws=cx,cw
        if passed:
            current=target; accepted=True
            accepted_points.append((target,xs.copy(),ws.copy()))
            step=min(.5,step*1.4)
        elif args.adaptive and accepted:
            step*=.5
        if best[0]<.01 or args.smoke:
            break
        if args.adaptive and accepted and step<1./128.:
            record['termination']='continuation-step-too-small'
            break
    record.update(true_goal=best[0],true_ok=bool(best[0]<.01),iterations=total_it,
                  restorations=total_resto,time=time.monotonic()-started,
                  final_continuation=current,final_allowance=allowance)
    if prefix is not None:
        record['total_time']=record['time']+prefix['metadata']['time']
        record['total_iterations']=total_it+prefix['metadata']['iterations']
        record['prefix_gain']=initial_metric-best[0]
    joints={}
    for joint in np.unique(task.model.actuator_trnid[:,0]):
        if joint<0:
            continue
        q=int(task.model.jnt_qposadr[joint]); name=task.model.joint(int(joint)).name
        joints[name]=dict(plan_excursion=float(np.max(np.abs(xs[:,q]-xs[0,q]))),
                          true_excursion=float(np.max(np.abs(best[2][:,q]-best[2][0,q]))))
    record['joint_motion']=joints
    np.savez_compressed(args.out/f'{args.label}_{args.task}_{args.seed}.npz',
                        us=best[1],xs=best[2],working_xs=xs,working_ws=ws)
    path=args.out/f'{args.label}_{args.task}_{args.seed}.json'
    path.write_text(json.dumps(record,indent=2))
    print('RESULT '+json.dumps({k:v for k,v in record.items() if k!='history'}),flush=True)


if __name__=='__main__':
    main()
