"""CPU integration: two-class links, KG field order, fixed sharding and recovery."""
import csv
import importlib.util
import json
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace, ModuleType

import numpy as np
import torch
from encode import _json_hash, _file_hash, PRECISIONS
from torch_geometric.data import Data

PROJECT = '/data1/xxr_data/GNN/GNN-Task_Relation'
sys.path.insert(0, PROJECT)
from ofa_datasets import OFA_collater
spec = importlib.util.spec_from_file_location('multi_eval', Path(__file__).with_name('evaluate.py'))
ev = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ev)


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


def write_caches(root, task):
    torch.manual_seed(12)
    reference = [torch.randn(len(texts), 4) for texts in task.texts]
    identity = {'task': task.task, 'fields': task.fields, 'group_sizes': [len(t) for t in task.texts],
                'text_sha256': _json_hash(task.texts), 'embedding_dim': 4}
    fingerprint = _json_hash(identity)
    for name, delta in [('fp32', 0), ('a8w8', .2), ('a4w4', .7)]:
        folder = root / name / task.task.split('_', 1)[0]
        folder.mkdir(parents=True)
        abits, wbits = PRECISIONS[name]
        state_hash = None
        if name != 'fp32':
            path = folder / f'{task.task}_quant_state.pt'
            torch.save({'schema_version': 1, 'precision': name,
                        'metadata': {'identity': identity, 'identity_sha256': fingerprint},
                        'state': {'abits': abits, 'wbits': wbits}}, path)
            state_hash = _file_hash(path)
        features = [x + (delta if index == 0 else 100*delta) for index,x in enumerate(reference)]
        torch.save({'schema_version': 1, 'task': task.task, 'fields': task.fields, 'features': features,
                    'node_ids': torch.arange(12), 'metadata': {'identity': identity, 'identity_sha256': fingerprint,
                    'precision': name, 'abits': abits, 'wbits': wbits, 'auxiliary_precision': name,
                    'quant_state_sha256': state_hash}}, folder / f'{task.task}.pt')
    return reference


fake = ModuleType('run.eval.eval_utils')
sys.modules['run.eval.eval_utils'] = fake
with tempfile.TemporaryDirectory(prefix='multi-eval-test-') as directory:
    root = Path(directory)
    checkpoint = root / 'checkpoint.pt'
    torch.save({'model': {}}, checkpoint)
    for name, classes in [('cora_link', 2), ('wn18rr', 11)]:
        task = Task(name, classes)
        cache = root / name / 'cache'
        reference = write_caches(cache, task)
        params = SimpleNamespace(seed=7, hop=2, max_nodes_per_hop=100, eval_batch_size=2,
                                 sampling_shard_size=4, num_classes=classes, emb_dim=4, num_layers=1,
                                 rwpe=None, dropout=0, JK='last', llm_name='ST', device='cpu',
                                 checkpoint=checkpoint, metric_name=task.metric)
        fake.load_fp32_model = lambda params, device: Model(params.num_classes).to(device)
        oracle = ev.verify_id_adapter(params, task, cache, samples=4)
        assert oracle['passed'] and oracle['max_abs_logit_difference'] == 0
        if classes == 2: assert set(oracle['query_labels']) == {0, 1}
        data = ev.build_id_datasets(params, task, reference)['test']
        direct = ev._materialize(data, params, 10007)
        partial = root / name / 'interrupted_sampling'
        def stop_after_first(event):
            if event['shards'] == 1: raise RuntimeError('simulated interruption')
        try:
            ev._materialize_sharded(data, params, 10007, partial, 'test', stop_after_first)
        except RuntimeError as error:
            assert str(error) == 'simulated interruption'
        else: raise AssertionError('sampling did not interrupt')
        recovered, _ = ev._materialize_sharded(data, params, 10007, partial, 'test')
        assert len(recovered) == len(direct)
        for a,b in zip(direct,recovered):
            ev._assert_graph_equal(a,b)
            assert np.array_equal(a.x,b.x) and np.array_equal(a.edge_attr,b.edge_attr)
        state = ev.run_observation(params, task, cache, root/name/'output')
        assert len(state['rows']) == 30
        assert all(r['query_count']==6 and r['loss_count']==6*classes for r in state['rows'])
        assert all(r['task']==name for r in state['rows'])
        assert all(r['baseline_auc'] is not None for r in state['rows']) if classes==2 else all(r['baseline_auc'] is None for r in state['rows'])
        assert any(abs(r['delta_loss']) > 1e-7 for r in state['rows'])
        # The shard implementation and plain list have identical outputs.
        baseline = ev._evaluate_graphs(Model(classes), direct, data.get_collate_fn(), torch.cat(reference), params, torch.device('cpu'))
        assert baseline['correct'] == state['baselines']['0']['correct']
        assert abs(baseline['loss']-state['baselines']['0']['loss']) < 1e-10
        fake.load_fp32_model = lambda *_: (_ for _ in ()).throw(AssertionError('completed resume loaded a model'))
        assert ev.run_observation(params, task, cache, root/name/'output') == state
        # A source change must not reuse finished metrics.
        if classes == 2:
            task.negative_edges['test'][0,0] = 7
            try: ev.run_observation(params, task, cache, root/name/'output')
            except ValueError as error: assert 'fingerprint mismatch' in str(error)
            else: raise AssertionError('changed negative edges accepted')
        else:
            task.raw.get_idx_split()['test'][1][0] = 4
            try: ev.run_observation(params, task, cache, root/name/'output')
            except ValueError as error: assert 'fingerprint mismatch' in str(error)
            else: raise AssertionError('changed KG relation labels accepted')
        print('PASS',name,'30 conditions, adapter, labels, shard/list equality, interrupted sampling recovery, full resume, source rejection')
