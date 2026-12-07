"""Read the five-task suite status without allocating a GPU or changing files."""
import argparse
import csv
import json
from pathlib import Path

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('suite', type=Path)
args = parser.parse_args()
with (args.suite / 'plan.tsv').open() as stream:
    plan = list(csv.DictReader(stream, delimiter='\t'))
for row in plan:
    output = args.suite / row['task']
    p = output / 'pipeline_status.json'
    state = json.loads(p.read_text()) if p.exists() else {'state': 'queued'}
    result = output / 'results.csv'
    count = len(list(csv.DictReader(result.open()))) if result.exists() else 0
    print(json.dumps({'task': row['task'], 'gpu': row['gpu'], 'state': state.get('state'),
                      'stage': state.get('stage'), 'phase': state.get('phase'),
                      'precision': state.get('precision'), 'conditions': f'{count}/30',
                      'updated_at': state.get('updated_at'), 'error': state.get('error'),
                      'csv': str(result)}, ensure_ascii=False))
