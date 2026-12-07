"""Read escape_quant progress without modifying any results or loading a model."""
import argparse
import csv
import json
from pathlib import Path

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('root', type=Path)
args = parser.parse_args()
with (args.root / 'plan.tsv').open() as stream:
    plan = list(csv.DictReader(stream, delimiter='\t'))
for row in plan:
    output = args.root / row['task']
    path = output / 'pipeline_status.json'
    state = json.loads(path.read_text()) if path.exists() else {'state': 'queued'}
    path = output / 'results.csv'
    rows = list(csv.DictReader(path.open())) if path.exists() else []
    print(json.dumps({'task': row['task'], 'strategy': 'escape_quant', 'gpu': row['gpu'],
                      'state': state.get('state'), 'stage': state.get('stage'),
                      'conditions': f'{len(rows)}/{row["expected_conditions"]}',
                      'updated_at': state.get('updated_at'), 'error': state.get('error'),
                      'csv': str(path)}, ensure_ascii=False))
