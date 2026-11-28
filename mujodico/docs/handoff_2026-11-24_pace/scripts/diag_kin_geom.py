import sys, json, numpy as np, mujoco
sys.path.insert(0,'.'); sys.path.insert(0,'../../handoff_2026-11-23_bench/scripts')
import bench_tasks as T, closure as CL, plan_check as PC, closure_kin as K
rows=[json.loads(l) for l in open('../results/closure/e11.jsonl')]
for task in ('GripperLegTwist','GripperPegInsert'):
  for r in [r for r in rows if r['task']==task][:6]:
    t=T.TASKS[task](r['seed']); m=t.model; C=CL.Closure(t); o=C.O[0]
    act_j=sorted({int(m.actuator_trnid[a,0]) for a in range(m.nu)}); qa=[m.jnt_qposadr[j] for j in act_j]
    x=np.array(t.x_0); x[qa]=r['q_end']
    d=mujoco.MjData(m); d.qpos[:]=x[:m.nq]; mujoco.mj_kinematics(m,d)
    R=d.xmat[o['body']].reshape(3,3); c=d.xipos[o['body']]
    gp=PC._gaps(m,d,o['geoms'],o['obj_geoms'])
    print(task, r['seed'], 'straddle', r['straddle'], 's', r['s_end'])
    for g,(dist,n) in zip(o['geoms'],gp):
      pl=R.T@(d.geom_xpos[g]-c); print('   ', m.geom(g).name, 'pos_obj', np.round(pl*100,2), 'cm  gap', round(dist*1e3,1), 'n_obj', np.round(R.T@n,2))
