"""Display the GPU0 HEAT queue and measured conditions for each alpha."""
import csv
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent / 'results'
latest = ROOT / 'latest.json'
alphas = {int(path.stem.removeprefix('alpha').removesuffix('_results'))
          for path in ROOT.glob('alpha*_results.csv')}
if latest.exists():
    info = json.loads(latest.read_text())
    print('tmux:', info['session'], 'GPU:', info['gpu'])
    alphas.update(info.get('alphas', [10]))
    status = Path(info['status'])
    if status.exists():
        print(status.read_text().strip())
for alpha in sorted(alphas):
    print(f'alpha={alpha}%')
    for backend in ('rgcn', 'rgat'):
        path = ROOT / backend / f'alpha{alpha}_results.csv'
        if path.exists():
            with path.open() as stream:
                rows = list(csv.DictReader(stream))
            fresh = sum(row['metric_source'] == 'fresh_inference' for row in rows)
            print(' ', backend, 'fresh pairs:', fresh, '/ 18; CSV rows:', len(rows), '/ 24')
    for task in ('cora_node', 'cora_link', 'pubmed_node', 'pubmed_link', 'wn18rr', 'arxiv'):
        path = ROOT / 'tasks' / f'alpha{alpha}' / task / 'status.json'
        if path.exists():
            status = json.loads(path.read_text())
            if status.get('state') not in ('pending', 'completed'):
                print(' ', task, status.get('state'), status.get('backend'), status.get('condition'),
                      status.get('processed_queries'), '/', status.get('total_queries'))
