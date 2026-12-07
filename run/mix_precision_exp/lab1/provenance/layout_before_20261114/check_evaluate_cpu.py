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

sys.path.insert(0, '/data1/xxr_data/GNN/GNN-Task_Relation')
from ofa_datasets import OFA_collater
spec = importlib.util.spec_from_file_location('lab_evaluate', Path(__file__).with_name('evaluate.py'))
evalmod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(evalmod)

# Numeric boundary behavior, same-degree ties, and all-equal input.
assign, groups = evalmod.degree_bins(torch.tensor([0, 1, 9, 10, 10, 99, 100]), binning="degree_width")
assert assign.tolist() == [9, 9, 9, 8, 8, 0, 0]
assert len(groups) == 10 and sum(g['group_size'] for g in groups) == 7
assert evalmod.degree_bins(torch.tensor([7, 7, 7]), binning="degree_width")[0].tolist() == [0, 0, 0]
assert evalmod.degree_bins(torch.tensor([0, 1]), binning="degree_width")[0].tolist() == [9, 0]

rank_ids, rank_groups = evalmod.degree_bins(torch.ones(2708, dtype=torch.long))
assert [group['group_size'] for group in rank_groups] == [271] * 8 + [270] * 2
assert rank_ids[:271].tolist() == [0] * 271

class Dataset:
    def __init__(self, groups): self.groups = groups
    def __len__(self): return 3
    def __getitem__(self, index):
        nodes, edges, noi, classes, prompt = self.groups
        neighbor = int(np.random.randint(0, 4))
        # Repeated original ID deliberately exercises every-occurrence replacement.
        ordinary_ids = [index, neighbor, neighbor]
        features = np.concatenate([nodes[ordinary_ids], noi, classes])
        count = len(features)
        graph = Data(x=features, edge_index=torch.tensor([[0, 1, 2], [1, 2, 0]]),
                     edge_attr=np.repeat(edges, 3, axis=0), y=torch.tensor([[index % 7]]),
                     edge_type=torch.zeros(3, dtype=torch.long), num_nodes=count)
        graph.true_nodes_mask = torch.arange(count) >= count - 7
        graph.target_node_mask = torch.arange(count) == 0
        graph.feat_node_mask = torch.arange(count) < 3
        graph.noi_node_mask = torch.arange(count) == 3
        graph.bin_labels = torch.zeros(count)
        graph.bin_labels[count - 7 + index % 7] = 1
        graph.num_classes = 7
        graph.sample_num_nodes = count
        return graph
    def get_collate_fn(self): return OFA_collater()

class Task:
    task = 'cora_node'
    fields = ['node_text_feat', 'edge_text_feat', 'noi_node_text_feat', 'class_node_text_feat', 'prompt_edge_text_feat']
    texts = [['n0','n1','n2','n3'], ['edge'], ['noi'], list('abcdefg'), ['prompt']]
    degree = torch.tensor([0, 10, 50, 100])
    split = {'train': torch.tensor([3]), 'valid': torch.tensor([3]), 'test': torch.arange(3)}
    graph = Data(edge_index=torch.tensor([[0, 1, 2], [1, 2, 3]]), y=torch.arange(4), num_nodes=4)
    def prepare(self, groups): return groups
    def build(self, params, prepared):
        return {name: Dataset(prepared) for name in ('train', 'val', 'test')}

class Model(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.scale = torch.nn.Parameter(torch.tensor(0.25))
    def forward(self, graph):
        graph.x = graph.x * self.scale
        sums = torch.zeros(graph.num_graphs, device=graph.x.device)
        sums.index_add_(0, graph.batch[graph.feat_node_mask], graph.x[graph.feat_node_mask].sum(-1))
        class_index = torch.arange(7, device=graph.x.device).repeat(graph.num_graphs)
        return (graph.x[graph.true_nodes_mask].sum(-1) + sums.repeat_interleave(7) * (class_index - 3) * 0.01).reshape(-1, 1)

fake_eval = ModuleType('run.eval.eval_utils')
fake_eval.load_fp32_model = lambda params, device: Model().to(device)
sys.modules['run.eval.eval_utils'] = fake_eval
with tempfile.TemporaryDirectory(prefix='lab1-eval-check-') as temp:
    root = Path(temp)
    checkpoint = root / 'checkpoint.pt'
    torch.save({'model': {}}, checkpoint)
    task = Task()
    torch.manual_seed(12)
    reference = [torch.randn(len(texts), 4) for texts in task.texts]
    identity = {'task': task.task, 'fields': task.fields,
                'group_sizes': [len(texts) for texts in task.texts],
                'text_sha256': _json_hash(task.texts), 'embedding_dim': 4}
    identity_hash = _json_hash(identity)
    for name, delta in [('fp32', 0), ('a8w8', 0.2), ('a4w4', 0.7), ('a10w8', 0.1)]:
        folder = root / 'cache' / name / 'cora'
        folder.mkdir(parents=True)
        features = [x + (delta if index == 0 else 100 * delta) for index, x in enumerate(reference)]
        abits, wbits = PRECISIONS[name]
        state_hash = None
        if name != 'fp32':
            state = {'schema_version': 1, 'task': task.task, 'precision': name,
                     'metadata': {'identity': identity, 'identity_sha256': identity_hash},
                     'state': {'abits': abits, 'wbits': wbits}}
            torch.save(state, folder / 'cora_node_quant_state.pt')
            state_hash = _file_hash(folder / 'cora_node_quant_state.pt')
        payload = {'schema_version': 1, 'task': task.task, 'fields': task.fields,
                   'features': features, 'node_ids': torch.arange(4),
                   'metadata': {'identity': identity, 'identity_sha256': identity_hash,
                                'precision': name, 'abits': abits, 'wbits': wbits,
                                'auxiliary_precision': name, 'quant_state_sha256': state_hash}}
        torch.save(payload, folder / 'cora_node.pt')
    params = SimpleNamespace(seed=7, hop=2, max_nodes_per_hop=100, eval_batch_size=2,
                             num_classes=7, emb_dim=4, num_layers=1, rwpe=None, dropout=0,
                             JK='last', llm_name='ST', device='cpu', checkpoint=checkpoint)
    oracle = evalmod.verify_id_adapter(params, task, root/'cache', samples=3)
    assert oracle['passed'] and oracle['max_abs_logit_difference'] == 0
    base = torch.cat(reference)
    changed = evalmod.condition_table(base, reference[0] + 0.7, torch.tensor([1, 3]), 'a4w4')
    assert torch.equal(changed[4:], base[4:])
    assert torch.equal(changed[[0,2]], base[[0,2]])
    state = evalmod.run_observation(params, task, root/'cache', root/'output', repeats=2)
    assert len(state['rows']) == 60 and len(state['baselines']) == 2
    assert all(row['query_count'] == 3 and row['loss_count'] == 21 for row in state['rows'])
    assert any(abs(row['delta_loss']) > 1e-7 for row in state['rows'])
    assert all(row['delta_loss'] == 0 for row in state['rows'] if row['empty'])
    assert all(abs(row['delta_acc'] + row['delta_acc_condition_minus_baseline_pp']) == 0 for row in state['rows'])
    assert json.loads((root/'output'/'status.json').read_text())['stage'] == 'complete'
    fake_eval.load_fp32_model = lambda *_: (_ for _ in ()).throw(AssertionError('completed resume loaded a model'))
    resumed = evalmod.run_observation(params, task, root/'cache', root/'output', repeats=2)
    assert resumed == state
    checkpoint.write_bytes(b'changed checkpoint')
    try:
        evalmod.run_observation(params, task, root/'cache', root/'output', repeats=2)
    except ValueError as error:
        assert 'fingerprint mismatch' in str(error)
    else:
        raise AssertionError('changed checkpoint was accepted')
    task.texts = [['changed', 'n1', 'n2', 'n3']] + task.texts[1:]
    try:
        evalmod._read_caches(task, root/'cache', params)
    except ValueError as error:
        assert 'text_sha256' in str(error)
    else:
        raise AssertionError('wrong-text cache was accepted')
    print(json.dumps({'passed': True, 'device': 'cpu', 'conditions': len(state['rows']),
                      'oracle_max_abs_logit_difference': oracle['max_abs_logit_difference'],
                      'resume_checked': True, 'fingerprint_rejection_checked': True}))
