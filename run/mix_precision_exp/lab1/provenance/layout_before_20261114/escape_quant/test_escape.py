"""CPU integration of complement precision assignment and source-baseline reuse."""
import ast
import copy
import csv
import json
from pathlib import Path
import sys
import tempfile
from types import ModuleType, SimpleNamespace

import numpy as np
import torch
from torch_geometric.data import Data

PROJECT = Path('/data1/xxr_data/GNN/GNN-Task_Relation')
MULTI = PROJECT / 'run/mix_precision_exp/lab1/multitask'
sys.path[:0] = [str(PROJECT), str(Path(__file__).parent), str(MULTI)]
from ofa_datasets import OFA_collater
from encode import _json_hash, _file_hash, PRECISIONS
import evaluate as ev
import escape_eval as escape

# Reuse only the fixture definitions, without executing the previous test suite.
tree = ast.parse((MULTI / 'test_evaluate_multi.py').read_text())
fixture_nodes = [node for node in tree.body
                 if isinstance(node, (ast.ClassDef, ast.FunctionDef))
                 and node.name in ('Dataset', 'Task', 'Model', 'write_caches')]
fixture = ast.Module(body=fixture_nodes, type_ignores=[])
exec(compile(fixture, str(MULTI / 'test_evaluate_multi.py'), 'exec'), globals())


def check_tables():
    reference = torch.arange(24, dtype=torch.float32).reshape(8, 3)
    alternative = -100 - torch.arange(15, dtype=torch.float32).reshape(5, 3)
    original = reference.clone()
    altered = escape.escape_table(reference, alternative, torch.tensor([1, 3]))
    assert torch.equal(altered[[1, 3]], reference[[1, 3]])
    assert torch.equal(altered[[0, 2, 4]], alternative[[0, 2, 4]])
    assert torch.equal(altered[5:], reference[5:])
    assert torch.equal(reference, original)
    assert torch.equal(escape.escape_table(reference, alternative, torch.arange(5)), reference)
    empty = escape.escape_table(reference, alternative, [])
    assert torch.equal(empty[:5], alternative) and torch.equal(empty[5:], reference[5:])
    try:
        escape.escape_table(reference, alternative, [5])
    except ValueError:
        pass
    else:
        raise AssertionError('Auxiliary node was accepted as an ordinary exemption')


check_tables()
fake_loader = ModuleType('run.eval.eval_utils')
fake_source = ModuleType('source_io')
sys.modules['run.eval.eval_utils'] = fake_loader
sys.modules['source_io'] = fake_source
with tempfile.TemporaryDirectory(prefix='escape-cpu-') as temporary:
    root = Path(temporary)
    checkpoint = root / 'checkpoint.pt'
    torch.save({'model': {}}, checkpoint)
    for task_name, classes in (('cora_link', 2), ('wn18rr', 11)):
        task = Task(task_name, classes)
        cache = root / task_name / 'cache'
        reference = write_caches(cache, task)
        params = SimpleNamespace(seed=7, hop=2, max_nodes_per_hop=100, eval_batch_size=2,
                                 num_classes=classes, emb_dim=4, num_layers=1, rwpe=None,
                                 dropout=0, JK='last', llm_name='ST', device='cpu',
                                 checkpoint=checkpoint, metric_name=task.metric)
        caches, files = ev._read_caches(task, cache, params)
        dataset = ev.build_id_datasets(params, task, reference)['test']
        graphs = ev._materialize(dataset, params, 10007)
        # Ordinary IDs can repeat and both query endpoints can be exempt or quantized.
        node_to_bin, groups = ev.degree_bins(task.degree, 'rank')
        selected_stats, _, _ = ev._graph_statistics(graphs, node_to_bin, sum(map(len, reference)))
        baseline = ev._evaluate_graphs(Model(classes), graphs, dataset.get_collate_fn(),
                                      torch.cat(reference), params, torch.device('cpu'))
        source = {'caches': caches, 'files': files, 'graph_repeats': [graphs],
                  'baselines': {'0': baseline}, 'node_to_bin': node_to_bin,
                  'groups': groups, 'statistics': [selected_stats],
                  'source_metadata': {'original_run': 'fixture-' + task_name}}
        source_dir = root / task_name / 'source'
        source_dir.mkdir()
        with (source_dir / 'node_bins.csv').open('w') as stream:
            stream.write('repeat,node_id,degree,bin_id\n')
            for node in range(12):
                stream.write(f'0,{node},{task.degree[node]},{int(node_to_bin[node])+1}\n')
        fake_source.load_reference = lambda *_: source
        fake_loader.load_fp32_model = lambda params, device: Model(params.num_classes).to(device)
        output = root / task_name / 'output'
        if classes == 2:
            def interrupt(event):
                if event.get('stage') == 'condition_complete' and event['conditions_completed'] == 7:
                    raise RuntimeError('intentional interruption')
            try:
                escape.run_escape(params, task, cache, source_dir, output, interrupt)
            except RuntimeError as error:
                assert str(error) == 'intentional interruption'
            else:
                raise AssertionError('Run did not interrupt')
            assert len(json.loads((output / 'results_state.json').read_text())['rows']) == 7
        result = escape.run_escape(params, task, cache, source_dir, output)
        assert len(result['rows']) == 20
        assert result['baseline_checks']['0']['passed']
        assert result['baseline_checks']['0']['loss_difference'] == 0
        # Independently construct the node feature rows for every output condition.
        for row in result['rows']:
            assert row['strategy'] == 'escape_quant'
            assert row['selected_precision'] == 'fp32'
            assert row['outside_precision'] == row['condition']
            assert row['query_count'] == 6 and row['loss_count'] == 6 * classes
            group_index = row['bin_id'] - 1
            condition = row['condition']
            ordinary = torch.stack([reference[0][node] if int(node_to_bin[node]) == group_index
                                    else caches[condition]['features'][0][node] for node in range(12)])
            oracle = ev._evaluate_graphs(Model(classes), graphs, dataset.get_collate_fn(),
                                        torch.cat([ordinary, *reference[1:]]), params, torch.device('cpu'))
            assert row['condition_correct'] == oracle['correct']
            assert abs(row['condition_loss'] - oracle['loss']) < 1e-12
            assert abs(row['delta_loss'] - (oracle['loss'] - baseline['loss'])) < 1e-12
            assert row['quantized_node_count'] == 12 - row['group_size']
            touched = unique_targets = 0
            exposed_targets = set()
            for graph in graphs:
                ids = torch.as_tensor(graph.x).reshape(-1).long()
                ordinary_ids = ids[ids < 12]
                affected = bool((node_to_bin[ordinary_ids] != group_index).any())
                touched += int(affected)
                if affected:
                    exposed_targets.update(ids[graph.target_node_mask].tolist())
            assert row['quantized_touched_query_count'] == touched
            assert row['quantized_distinct_touched_targets'] == len(exposed_targets)
        with (output / 'results.csv').open() as stream:
            csv_rows = list(csv.DictReader(stream))
        assert len(csv_rows) == 20 and 'exempt_touched_query_count' in csv_rows[0]
        assert 'sampled_node_occurrences' not in csv_rows[0]
        # Exact completed resume should not load or run the GNN again.
        fake_loader.load_fp32_model = lambda *_: (_ for _ in ()).throw(AssertionError('loaded after completion'))
        resumed = escape.run_escape(params, task, cache, source_dir, output)
        assert resumed == result
        source['source_metadata']['original_run'] += '-changed'
        try:
            escape.run_escape(params, task, cache, source_dir, output)
        except ValueError as error:
            assert 'fingerprint mismatch' in str(error)
        else:
            raise AssertionError('Changed source accepted')
        # Recomputed FP32 must match the original source baseline before interventions.
        fake_loader.load_fp32_model = lambda params, device: Model(params.num_classes).to(device)
        bad_source = copy.deepcopy(source)
        bad_source['baselines']['0']['loss'] += .01
        fake_source.load_reference = lambda *_: bad_source
        try:
            escape.run_escape(params, task, cache, source_dir, root/task_name/'bad-baseline')
        except ValueError as error:
            assert 'does not reproduce' in str(error)
        else:
            raise AssertionError('Changed baseline accepted')
        print('PASS', task_name, '20 conditions, complementary features, FP32 baseline, coverage, CSV, resume and mismatch checks')
print('PASS ordinary-only table changes, all/empty exemptions, auxiliary preservation')
