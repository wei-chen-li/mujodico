"""Inspect loaded opposition in exact-law bar replays, rather than near-contact alone."""
import json
from pathlib import Path
import numpy as np
from general_solver import DOCS
import fulllaw_patch
fulllaw_patch.apply()
import mechlib as M
from mujodico.examples.methods import IppasLiftedMultipleShooting, util

ROOT=Path(__file__).resolve().parents[1]


def groups(task, geometry):
    thumb=[];other=[];m=task.model
    for i,pair in enumerate(geometry):
        names=[]
        for geom in pair:
            body=int(m.geom_bodyid[geom])
            while body:
                adr=int(m.body_jntadr[body]);n=int(m.body_jntnum[body])
                if adr>=0:
                    names.extend(m.joint(j).name for j in range(adr,adr+n))
                body=int(m.body_parentid[body])
        if any(name.startswith('thj') for name in names): thumb.append(i)
        elif any(name.startswith(('ffj','mfj','rfj')) for name in names):other.append(i)
    return thumb,other


def main():
    output=[]
    for seed in (0,1):
        task=M.T.TASKS['AllegroBarLift'](seed)
        M._K.clear();k=M.setup(task);thumb,other=groups(task,k['geom'])
        judge=IppasLiftedMultipleShooting(task)
        mass=sum(task.model.body_mass[task.model.jnt_bodyid[j]]
                 for j in range(task.model.njnt) if task.model.jnt_type[j]==0)
        weight=float(mass*np.linalg.norm(task.model.opt.gravity))
        for label in ('H_BASE','H_REACH'):
            path=ROOT/'results/held'/f'{label}_AllegroBarLift_{seed}.npz'
            if not path.exists(): continue
            controls=np.load(path)['us']
            x,c=map(np.asarray,judge.rollout(np.asarray(task.x_0),controls,0.))
            force=M.world_forces(task,x,c);fn=force['fn'];frames=force['frame']
            loaded=np.zeros(len(controls),bool);max_run=0
            gap_counts={str(mm):0 for mm in (.5,1.,3.,6.)}
            for i in thumb:
                for j in other:
                    opposed=np.sum(frames[:,i,0]*frames[:,j,0],axis=1)<-.3
                    pair=opposed&(fn[:,i]>.05*weight)&(fn[:,j]>.05*weight)
                    loaded|=pair
                    run=0
                    for value in pair:
                        run=run+1 if value else 0;max_run=max(max_run,run)
            for mm in (.5,1.,3.,6.):
                present=np.zeros(len(controls),bool)
                for i in thumb:
                    for j in other:
                        present|=((force['dist'][:,i]<mm/1000)&(force['dist'][:,j]<mm/1000)&
                                  (np.sum(frames[:,i,0]*frames[:,j,0],axis=1)<-.3))
                gap_counts[str(mm)]=int(present.sum())
            metric=float(util.state_cost(np.asarray(getattr(task,'metric_Q',task.Q)),np.asarray(task.x_goal),x[-1],task.quaternion_w_idxs))
            row=dict(label=label,seed=seed,metric=metric,weight_N=weight,
                     max_thumb_force_N=float(fn[:,thumb].max()),
                     max_other_force_N=float(fn[:,other].max()),
                     loaded_opposition_steps=int(loaded.sum()),
                     max_pair_loaded_opposition_seconds=max_run*task.model.opt.timestep,
                     geometric_opposition_steps_by_gap_mm=gap_counts)
            indices=np.flatnonzero(loaded)
            row['horizon_seconds']=len(controls)*task.model.opt.timestep
            if indices.size:
                first,last=int(indices[0]),int(indices[-1]);dt=task.model.opt.timestep
                q=int(next(task.model.jnt_qposadr[j] for j in range(task.model.njnt) if task.model.jnt_type[j]==0))
                wrist=int(task.model.joint('wz').qposadr[0])
                row.update(first_loaded_opposition_seconds=first*dt,last_loaded_opposition_seconds=last*dt,
                           hand_z_change_after_first_opposition_mm=1000*float(x[-1,wrist]-x[first,wrist]),
                           object_z_change_after_first_opposition_mm=1000*float(x[-1,q+2]-x[first,q+2]),
                           object_z_at_first_opposition_mm=1000*float(x[first,q+2]-x[0,q+2]))
            output.append(row);print(json.dumps(row),flush=True)
    (ROOT/'results/grasp_diagnosis.json').write_text(json.dumps(output,indent=2))


if __name__=='__main__': main()
