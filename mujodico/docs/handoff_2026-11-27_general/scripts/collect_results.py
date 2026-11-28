"""Collect completed screens, preserving backend and experiment distinctions."""
import collections
import csv
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / 'results'


def main():
    rows = []
    mechanisms = []
    for folder in ('pilot_dynamics', 'held', 'model', 'tools', 'composed', 'curvature', 'admitted'):
        for path in sorted((RESULTS / folder).glob('*.json')):
            item = json.loads(path.read_text())
            if item.get('configuration', {}).get('smoke'):
                continue
            rows.append(dict(screen=folder, task=item['task'], seed=item['seed'],
                             label=item['label'], metric=item['true_goal'],
                             solved=item['true_ok'], seconds=item.get('total_time', item['time']),
                             iterations=item.get('total_iterations', item['iterations']),
                             source=str(path.relative_to(ROOT))))
            history = [h for h in item['history'] if 'plan_metric' in h]
            if history:
                h = min(history, key=lambda h: h['plan_metric'])
                if item.get('diagnostic_version', 1) < 2:
                    h = dict(h, residuals={k:v for k,v in h['residuals'].items() if k != 'physical_dyn'})
                mechanisms.append(dict(screen=folder, task=item['task'], seed=item['seed'],
                                       label=item['label'], closest_lifted_endpoint=h,
                                       physical_best=item['true_goal']))
    path = RESULTS / 'existing' / 'rows.jsonl'
    if path.exists():
        latest = {(r['task'], r['seed'], r['label']): r
                  for r in map(json.loads, path.read_text().splitlines())}
        for r in latest.values():
            rows.append(dict(screen='PLF-V', task=r['task'], seed=r['seed'], label=r['label'],
                             metric=r['true_goal'], solved=r['true_ok'], seconds=r['time'],
                             iterations=r['it'] + r['ip_its'], source=str(path.relative_to(ROOT))))
    with (RESULTS / 'completed.csv').open('w') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    (RESULTS / 'mechanisms.json').write_text(json.dumps(mechanisms, indent=2))
    groups = collections.defaultdict(list)
    for r in rows:
        groups[r['screen'], r['task'], r['label']].append(r)
    table = ['| Screen | Task | Arm | Solved | Seeds | Best physical metric |',
             '|---|---|---|---:|---|---:|']
    for (screen, task, label), rs in sorted(groups.items()):
        table.append(f'| {screen} | {task} | {label} | {sum(r["solved"] for r in rs)}/{len(rs)} | '
                     f'{",".join(str(r["seed"]) for r in sorted(rs,key=lambda r:r["seed"]))} | '
                     f'{min(r["metric"] for r in rs):.8g} |')
    (RESULTS / 'completed_table.md').write_text('\n'.join(table) + '\n')
    manifest = {str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest()
                for p in sorted((ROOT / 'scripts').glob('*')) if p.is_file()}
    (RESULTS / 'source_manifest_final.json').write_text(json.dumps(manifest, indent=2) + '\n')
    for screen in sorted({r['screen'] for r in rows}):
        rs = [r for r in rows if r['screen'] == screen]
        print(screen, len(rs), 'completed,', sum(r['solved'] for r in rs), 'solved')


if __name__ == '__main__':
    main()
