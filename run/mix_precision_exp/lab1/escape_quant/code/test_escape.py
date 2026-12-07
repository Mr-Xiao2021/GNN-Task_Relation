"""CPU integration of complement precision assignment and source-baseline reuse."""
import csv
import json
from pathlib import Path
import sys
import tempfile
from types import ModuleType, SimpleNamespace

import numpy as np
import torch
from torch_geometric.data import Data

PROJECT = Path(__file__).resolve().parents[5]
MULTI = PROJECT / 'run/mix_precision_exp/lab1/select_quant/code/multitask'
sys.path[:0] = [str(PROJECT), str(Path(__file__).parent), str(MULTI)]
from ofa_datasets import OFA_collater
import evaluate as ev
import escape_eval as escape

class Dataset:
    pos_index = 3
    def __init__(self, task, groups):
        self.task = task
        self.groups = dict(zip(task.fields, groups))
    def __len__(self): return 6
    def __getitem__(self, index):
        groups, classes = self.groups, self.task.classes
        nodes = groups['node_text_feat']
        # Exercise both random streams and duplicate occurrences of a neighbor.
        neighbor = int(np.random.randint(0, 12))
        other = int(torch.randint(0, 12, (1,)))
        ids = [index, (index+1) % 12, neighbor, neighbor, other]
        feats = np.concatenate([nodes[ids], groups['noi_node_text_feat'], groups['class_node_text_feat']])
        count = len(feats)
        label = int(index < 3) if classes == 2 else index
        graph = Data(x=feats, edge_index=torch.tensor([[0, 1, 2], [1, 2, 0]]),
                     edge_attr=groups['edge_text_feat'][[0, 1, 2]], y=torch.tensor([[label]]),
                     edge_type=torch.zeros(3, dtype=torch.long), num_nodes=count)
        graph.true_nodes_mask = torch.arange(count) >= count - classes
        graph.target_node_mask = torch.arange(count) < 2
        graph.feat_node_mask = torch.arange(count) < 5
        graph.noi_node_mask = torch.arange(count) == 5
        graph.bin_labels = torch.zeros(count)
        graph.bin_labels[count - classes + label] = 1
        graph.num_classes = classes
        graph.sample_num_nodes = count
        return graph
    def get_collate_fn(self): return OFA_collater()


class Task:
    def __init__(self, name, classes):
        self.task, self.classes = name, classes
        self.metric = 'auc' if classes == 2 else 'accuracy'
        self.fields = (['node_text_feat', 'edge_text_feat', 'class_node_text_feat', 'prompt_edge_text_feat', 'noi_node_text_feat']
                       if name == 'wn18rr' else ['node_text_feat', 'edge_text_feat', 'noi_node_text_feat', 'class_node_text_feat', 'prompt_edge_text_feat'])
        texts = {'node_text_feat': [f'n{i}' for i in range(12)], 'edge_text_feat': ['e0', 'e1', 'inverse'],
                 'noi_node_text_feat': ['noi'], 'class_node_text_feat': [f'c{i}' for i in range(classes)],
                 'prompt_edge_text_feat': ['prompt']}
        self.texts = [texts[field] for field in self.fields]
        self.degree = torch.arange(12)
        self.split = {'train': torch.arange(2), 'valid': torch.arange(2, 4), 'test': torch.arange(4, 10)}
        self.graph = Data(edge_index=torch.tensor([[0,1,2],[1,2,3]]), num_nodes=12)
        if name != 'wn18rr': self.graph.y = torch.arange(12)
        self.topology = self.graph.edge_index
        self.negative_edges = {name: torch.tensor([[8, 9]]) for name in self.split} if classes == 2 else None
        converted = {name: [[[0, 1], [2, 3]], [0, 1]] for name in self.split}
        self.raw = SimpleNamespace(get_idx_split=lambda: converted)
    def prepare(self, groups): return groups
    def build(self, params, prepared):
        return {name: Dataset(self, prepared) for name in ('train', 'val', 'test')}


class Model(torch.nn.Module):
    def __init__(self, classes):
        super().__init__()
        self.classes = classes
        self.scale = torch.nn.Parameter(torch.tensor(0.25))
    def forward(self, graph):
        graph.x = graph.x * self.scale
        sums = torch.zeros(graph.num_graphs, device=graph.x.device)
        sums.index_add_(0, graph.batch[graph.feat_node_mask], graph.x[graph.feat_node_mask].sum(-1))
        idx = torch.arange(self.classes, device=graph.x.device).repeat(graph.num_graphs)
        return (graph.x[graph.true_nodes_mask].sum(-1) + sums.repeat_interleave(self.classes) * (idx-1) * .03).reshape(-1, 1)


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
sys.modules['run.eval.eval_utils'] = fake_loader
with tempfile.TemporaryDirectory(prefix='escape-cpu-') as temporary:
    root = Path(temporary)
    checkpoint = root / 'checkpoint.pt'
    torch.save({'model': {}}, checkpoint)
    for task_name, classes in (('cora_link', 2), ('wn18rr', 11)):
        task = Task(task_name, classes)
        torch.manual_seed(12)
        reference = [torch.randn(len(texts), 4) for texts in task.texts]
        caches = {'fp32': {'features': reference}}
        for name, delta in zip(escape.CONDITIONS, (.2, .4, .7)):
            caches[name] = {'features': [x + delta for x in reference]}
        params = SimpleNamespace(seed=7, hop=2, max_nodes_per_hop=100, eval_batch_size=2,
                                 num_classes=classes, emb_dim=4, num_layers=1, rwpe=None,
                                 dropout=0, JK='last', llm_name='ST', device='cpu',
                                 checkpoint=checkpoint, metric_name=task.metric)
        dataset = ev.build_id_datasets(params, task, reference)['test']
        graphs = ev._materialize(dataset, params, 10007)
        # Ordinary IDs can repeat and both query endpoints can be exempt or quantized.
        node_to_bin, groups = ev.degree_bins(task.degree, 'rank')
        selected_stats, _, _ = ev._graph_statistics(graphs, node_to_bin, sum(map(len, reference)))
        baseline = ev._evaluate_graphs(Model(classes), graphs, dataset.get_collate_fn(),
                                      torch.cat(reference), params, torch.device('cpu'))
        context = dict(task=task, params=params, caches=caches, graphs=graphs,
                       groups=groups, statistics=selected_stats, collate_fn=dataset.get_collate_fn(),
                       metadata={'features': {key: key for key in caches}, 'version': 1})
        fake_loader.load_fp32_model = lambda params, device: Model(params.num_classes).to(device)
        output = root / task_name / 'output'
        if classes == 2:
            def interrupt(event):
                if event.get('stage') == 'condition_complete' and event['conditions_completed'] == 7:
                    raise RuntimeError('intentional interruption')
            try:
                escape.run_escape(context, baseline, output, interrupt)
            except RuntimeError as error:
                assert str(error) == 'intentional interruption'
            else:
                raise AssertionError('Run did not interrupt')
            assert len(json.loads((output / 'results_state.json').read_text())['rows']) == 7
        result = escape.run_escape(context, baseline, output)
        assert len(result['rows']) == 30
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
        assert len(csv_rows) == 30 and 'exempt_touched_query_count' in csv_rows[0]
        assert 'sampled_node_occurrences' not in csv_rows[0]
        # Exact completed resume should not load or run the GNN again.
        fake_loader.load_fp32_model = lambda *_: (_ for _ in ()).throw(AssertionError('loaded after completion'))
        resumed = escape.run_escape(context, baseline, output)
        assert resumed == result
        context['metadata']['version'] = 2
        try:
            escape.run_escape(context, baseline, output)
        except ValueError as error:
            assert 'fingerprint mismatch' in str(error)
        else:
            raise AssertionError('Changed source accepted')
        # Recomputed FP32 must match the original source baseline before interventions.
        fake_loader.load_fp32_model = lambda params, device: Model(params.num_classes).to(device)
        try:
            escape.run_escape(context, {**baseline, 'loss': baseline['loss'] + .01}, root/task_name/'bad-baseline')
        except ValueError as error:
            assert 'does not reproduce' in str(error)
        else:
            raise AssertionError('Changed baseline accepted')
        print('PASS', task_name, '30 conditions, complementary features, FP32 baseline, coverage, CSV, resume and mismatch checks')
print('PASS ordinary-only table changes, all/empty exemptions, auxiliary preservation')
