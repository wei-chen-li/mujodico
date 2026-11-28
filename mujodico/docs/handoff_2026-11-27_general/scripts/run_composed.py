"""Zero-start PLF-V followed by a constrained corrector; no external initial guess.

Default reproduces the prefix from zero. The experiment can reuse its own
already-executed, verified zero-start prefix across controlled ablations;
that prefix's full time/iterations and provenance remain in every result.
"""
import argparse,hashlib,json,os,subprocess,sys
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[1]


def main():
    p=argparse.ArgumentParser();p.add_argument('task');p.add_argument('seed',type=int)
    p.add_argument('label',choices=['C_GOAL','C_REACH','C_ALL','A_GOAL','A_REACH','A_ALL'])
    p.add_argument('--reuse-experiment-prefix',action='store_true')
    p.add_argument('--smoke',action='store_true')
    a=p.parse_args();results=ROOT/'results'
    template=next(j for j in map(json.loads,(results/'existing_queue.jsonl').read_text().splitlines())
                  if j['id']==f'XB_{a.task}_{a.seed}')
    if a.reuse_experiment_prefix:
        folder=results/'existing';label='XB'
    else:
        folder=results/'composed_prefix';folder.mkdir(exist_ok=True);label='CP_PREFIX'
        argv=list(template['args']);argv[2]=label;argv[3]=str(folder/'rows.jsonl')
        env=dict(os.environ,**template['env']);env['SAVE_DIR']=str(folder)
        subprocess.run([sys.executable,str(ROOT/'scripts'/'launch_existing.py'),*argv],env=env,check=True)
    rows=[r for r in map(json.loads,(folder/'rows.jsonl').read_text().splitlines())
          if (r['task'],r['seed'],r['label'])==(a.task,a.seed,label)]
    if not rows:
        raise ValueError('the zero-start prefix has not completed')
    row=rows[-1]
    assert row['cfg']['warm']=='pip' and row['cfg']['from_us'] is None
    plan=folder/f'{label}_{a.task}_{a.seed}.npz'
    controls=np.load(plan)['us']
    metadata=dict(task=a.task,seed=a.seed,label=label,zero_start=True,
                  configuration=row['cfg'],source=str(plan),
                  sha256=hashlib.sha256(plan.read_bytes()).hexdigest(),
                  true_goal=row['true_goal'],time=row['time'],iterations=row['it']+row['ip_its'])
    print('ZERO_START_PREFIX '+json.dumps(metadata),flush=True)
    from run_general import main as correct
    sys.argv=[str(ROOT/'scripts'/'run_general.py'),a.task,str(a.seed),'--label',a.label,
              '--out',str(results/'composed'),'--restore','1','--adaptive','1',
              '--goal','adaptive','--hold-goal-restoration','1','--state-bounds','0',
              '--hessian-rows','dynamics','--select','feasible-cost',
              '--first-iters','400','--iters','100','--stages','12','--chunk','40']
    if a.label.endswith(('REACH','ALL')):
        sys.argv+=['--reach','1']
    if a.label.endswith('ALL'):
        sys.argv+=['--model-path','both']
    if a.label.startswith('A_'):
        sys.argv+=['--auto-start','1']
    if a.smoke:
        sys.argv+=['--smoke','--iters','2','--first-iters','2','--chunk','1']
    correct(prefix=dict(controls=controls,metadata=metadata))


if __name__=='__main__':main()
