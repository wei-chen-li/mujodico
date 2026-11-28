"""Compact live diagnostics, including failed child processes."""
from pathlib import Path
import json
r=Path(__file__).resolve().parents[1]/'results'
for path in sorted((r/'logs').glob('*.log')):
    if path.name.startswith(('cpu','gpu','existing','validate','smoke','inertia')):
        continue
    with path.open('rb') as f:
        f.seek(max(0,path.stat().st_size-50000)); text=f.read().decode(errors='replace')
    row=None
    for line in text.splitlines():
        if line.startswith('{'):
            try:
                candidate=json.loads(line)
            except ValueError:
                continue
            if 'plan_metric' in candidate:
                row=candidate
    if 'Traceback (most recent call last)' in text:
        print(path.stem,'ERROR',text.splitlines()[-1])
    elif row:
        q=row['residuals']
        print(f'{path.stem:38s} stage {row["stage"]} it {row["iteration"]:3} '
              f'mode {row["mode"]} plan {row["plan_metric"]:.4g} true {row["true_metric"]:.4g} '
              f'eq {q["eq"]:.2g} dyn {q["physical_dyn"]:.2g} goal {q["inequality"]:.2g}')
    elif text:
        print(path.stem,'initializing/compiling')
