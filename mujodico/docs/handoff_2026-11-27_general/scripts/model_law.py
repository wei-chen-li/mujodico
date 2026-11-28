"""Runtime planning-model continuation, confined to marked planning models.

Mass/inertia and their MuJoCo reference quantities are tabulated from
physical models with mj_setConst, then linearly interpolated on a 9-point
grid. All endpoint fields are exact. Normal blur keeps true contact gaps
and points. One alpha is shared by the force law and force application.
"""
import copy
import numpy as np
import jax
import jax.numpy as jp
import mujoco
SPEC={}


def setup(task,mode='both',blur=True):
    from mujodico import mjx
    from mujodico.trajopt._src import transcriptions as tr
    import fulllaw_patch
    from mujodico.mjx._src import collision_driver as CD, math as mmath
    from round_patch import robot_geom_mask
    m=task.model
    fields=['body_mass','body_inertia','body_subtreemass','body_invweight0','dof_invweight0','dof_M0']
    tables={name:[] for name in fields}
    for alpha in np.linspace(0.,1.,9):
        pm=copy.deepcopy(m)
        for joint in range(pm.njnt):
            if pm.jnt_type[joint]!=mujoco.mjtJoint.mjJNT_FREE:
                continue
            body=int(pm.jnt_bodyid[joint])
            if mode in ('mass','both'):
                pm.body_mass[body]*=np.exp((1.-alpha)*np.log(.3))
            if mode in ('inertia','both'):
                pm.body_inertia[body]*=np.exp((1.-alpha)*np.log(10.))
        mujoco.mj_setConst(pm,mujoco.MjData(pm))
        mm=mjx.put_model(pm,impl='jax',contact_approximation=task.contact_approx,
                         contact_smoothing=task.contact_smoothing)
        for name in fields:
            tables[name].append(np.asarray(getattr(mm,name)))
    SPEC.update(alpha=jp.asarray(1.),tables={k:jp.asarray(np.stack(v)) for k,v in tables.items()},
                mode=mode,blur=blur)
    if getattr(mjx.forward,'_general_model',False):
        return

    def transform(model):
        marker=model.opt._impl.contact_far_field_margin
        if marker is None or marker<0:
            return model
        point=jp.clip(SPEC['alpha'],0.,1.)*8.
        lo=jp.minimum(jp.floor(point).astype(int),7); weight=point-lo
        updates={}
        for name,values in SPEC['tables'].items():
            # Choosing endpoints directly makes exact recovery independent
            # of the arithmetic used for interpolation.
            value=(1.-weight)*values[lo]+weight*values[lo+1]
            value=jp.where(SPEC['alpha']>=1.,values[-1],value)
            updates[name]=value
        return model.replace(**updates)
    original_forward=mjx.forward
    def forward(model,data):
        return original_forward(transform(model),data)
    forward._general_model=True
    mjx.forward=forward
    original_step=tr._step_given_efc_force
    def step(model,*a,**kw):
        return original_step(transform(model),*a,**kw)
    tr._step_given_efc_force=step
    fulllaw_patch._step_given_efc_force=step

    if blur:
        key=(mujoco.mjtGeom.mjGEOM_SPHERE,mujoco.mjtGeom.mjGEOM_BOX)
        original=CD._COLLISION_FUNC[key]
        def collider(model,data,k,geom):
            dist,pos,frame=original(model,data,k,geom)
            marker=model.opt._impl.contact_far_field_margin
            if marker is None or marker<0:
                return dist,pos,frame
            ga,gb=geom.T
            p=data.geom_xpos[ga]-data.geom_xpos[gb]
            R=data.geom_xmat[gb]
            local=jp.einsum('nji,nj->ni',R,p)
            half=model.geom_size[gb,:3]
            core=half-jp.min(half,axis=1,keepdims=True)
            radial=local-jp.clip(local,-core,core)
            radial=-jp.einsum('nij,nj->ni',R,radial)
            radial=radial/jp.sqrt(jp.sum(radial*radial,axis=1,keepdims=True)+1e-30)
            amount=(1.-SPEC['alpha'])*jp.asarray(robot_geom_mask(model))[ga]
            normal=(1.-amount[:,None])*frame[:,0,:]+amount[:,None]*radial
            normal=normal/jp.sqrt(jp.sum(normal*normal,axis=1,keepdims=True)+1e-30)
            modified=jax.vmap(mmath.make_frame)(normal)
            result=jp.where((amount>0.)[:,None,None],modified,frame)
            return dist,pos,result
        collider.ncon=original.ncon
        CD._COLLISION_FUNC[key]=collider
    print('MODEL_PATH',dict(mode=mode,blur=blur,grid=9,fields=fields),flush=True)


def call(fun,alpha,*a,**kw):
    old=SPEC['alpha'];SPEC['alpha']=alpha
    try:
        return fun(*a,**kw)
    finally:
        SPEC['alpha']=old
