"""Independently replay the matched PLF-V outputs with original actuator bounds."""
import hashlib
import json
from pathlib import Path
import numpy as np
from general_solver import DOCS
import fulllaw_patch
fulllaw_patch.apply()
import bench_tasks, mech_tasks
from mujodico.examples.methods import IppasLiftedMultipleShooting, util

ROOT=Path(__file__).resolve().parents[1]
R=ROOT/'results'


def main():
    rows=list(map(json.loads,(R/'existing/rows.jsonl').read_text().splitlines()))
    output=[]
    for name in ('GripperCubeLift','GripperCubeStack'):
        for seed in (0,1):
            task=bench_tasks.TASKS[name](seed)
            judge=IppasLiftedMultipleShooting(task)
            cache={}
            for row in rows:
                if row['task']!=name or row['seed']!=seed:continue
                path=R/'existing'/f'{row["label"]}_{name}_{seed}.npz'
                u=np.load(path)['us'];bounded=np.clip(u,*task.u_bounds)
                key=hashlib.sha256(bounded.tobytes()).hexdigest()
                if key not in cache:
                    x,_=judge.rollout(np.asarray(task.x_0),bounded,0.)
                    cache[key]=float(util.state_cost(np.asarray(getattr(task,'metric_Q',task.Q)),
                                                    np.asarray(task.x_goal),np.asarray(x[-1]),
                                                    task.quaternion_w_idxs))
                metric=cache[key]
                item=dict(task=name,seed=seed,label=row['label'],reported_metric=row['true_goal'],
                          replay_metric=metric,replay_success=metric<.01,
                          metric_delta=metric-row['true_goal'],
                          max_control_clipping=float(np.max(abs(u-bounded))),
                          controls_sha256=key)
                output.append(item);print(json.dumps(item),flush=True)
    (R/'existing_replay_verification.json').write_text(json.dumps(output,indent=2))


if __name__=='__main__':main()
