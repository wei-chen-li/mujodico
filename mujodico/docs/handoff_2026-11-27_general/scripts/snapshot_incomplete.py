"""Preserve partial logs and best-plan references without counting them as completed runs."""
import datetime
import json
from pathlib import Path
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
R=ROOT/'results'


def main():
    finished={r['id']:r for r in map(json.loads,(R/'finished.jsonl').read_text().splitlines())}
    stopfile=R/'stopped_screen.json'
    stopped=set(json.loads(stopfile.read_text())['run_ids']) if stopfile.exists() else set()
    completed=set()
    initial={}
    for folder in ('pilot_dynamics','held','model','tools','curvature','admitted','composed'):
        for p in (R/folder).glob('*.json'):
            row=json.loads(p.read_text())
            if row.get('configuration',{}).get('smoke'):continue
            key=f'{row["label"]}_{row["task"]}_{row["seed"]}'
            completed.add(key)
            if folder!='composed':
                initial.setdefault((row['task'],row['seed']),row['initial_metric'])
    existing=R/'existing/rows.jsonl'
    for row in map(json.loads,existing.read_text().splitlines()):
        completed.add(f'{row["label"]}_{row["task"]}_{row["seed"]}')
    output=[]
    for q in R.glob('*_queue.jsonl'):
        claimed=set(q.with_suffix('.claimed').read_text().splitlines())
        for job in map(json.loads,q.read_text().splitlines()):
            ident=job['id']
            if ident not in claimed or ident in completed:continue
            log=R/'logs'/f'{ident}.log'
            if not log.exists():continue
            history=[];prefix=None
            for line in log.read_text().splitlines():
                if line.startswith('{"stage"'):history.append(json.loads(line))
                elif line.startswith('ZERO_START_PREFIX '):prefix=json.loads(line.split(' ',1)[1])
            task,seed=job['args'][0],int(str(job['args'][1]).split(':')[0])
            metrics=[h['true_metric'] for h in history]
            baseline=prefix['true_goal'] if prefix else initial.get((task,seed))
            if baseline is not None:metrics.append(baseline)
            plans=list(R.glob(f'*/{ident}_best.npz'))
            if plans:metrics.append(float(np.load(plans[0])['metric']))
            row=dict(id=ident,status=('stopped-screen' if ident in stopped else 'process-failed' if finished.get(ident,{}).get('exit_code',0)!=0 else 'incomplete'),command=job,process=finished.get(ident),
                     queue=q.name,log=str(log.relative_to(ROOT)),
                     zero_control_metric_reference=None if prefix else baseline,
                     prefix=prefix,best_physical_metric_observed=min(metrics) if metrics else None,
                     best_plan=str(plans[0].relative_to(ROOT)) if plans else None,
                     inspected_iterations=sum(max(h['iteration'] for h in history if h['stage']==s)
                                              for s in {h['stage'] for h in history}),
                     last=history[-1] if history else None)
            output.append(row)
    target=dict(captured_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),
                note='Partial runs are excluded from completed.csv and solved denominators.',runs=output)
    (R/'incomplete_snapshot.json').write_text(json.dumps(target,indent=2))
    print(len(output),'incomplete runs snapshotted')


if __name__=='__main__':main()
