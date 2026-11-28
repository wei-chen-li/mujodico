"""Read completed experiments without importing simulation or touching running jobs."""
import collections,json,statistics,sys
from pathlib import Path
root=Path(__file__).resolve().parents[1]/'results'
groups=collections.defaultdict(list)
directory=root/(sys.argv[1] if len(sys.argv)>1 else 'pilot_dynamics')
for path in directory.glob('*.json'):
    row=json.loads(path.read_text())
    if row.get('configuration',{}).get('smoke'): continue
    groups[row['task'],row['label']].append(row)
for (task,label),rows in sorted(groups.items()):
    ok=sum(r['true_ok'] for r in rows)
    metrics=[r['true_goal'] for r in rows]
    print(f'{task:24s} {label:6s} {ok}/{len(rows)} solved | median metric {statistics.median(metrics):.5g} | '
          f'median seconds {statistics.median(r["time"] for r in rows):.0f} | '
          f'restorations {sum(r["restorations"] for r in rows)} | seeds {sorted(r["seed"] for r in rows)}')
finished=root/'finished.jsonl'
if finished.exists():
    jobs={j['id']:j for j in map(json.loads,finished.read_text().splitlines())}
    prefix={'pilot_dynamics':'D_','held':'H_','model':'M_','tools':'T_'}.get(directory.name,'')
    stopfile=root/'stopped_screen.json'
    stopped=set(json.loads(stopfile.read_text())['run_ids']) if stopfile.exists() else set()
    failed=[j['id'] for j in jobs.values() if j['exit_code']!=0 and j['id'].startswith(prefix) and j['id'] not in stopped]
    print('process failures:',failed)
