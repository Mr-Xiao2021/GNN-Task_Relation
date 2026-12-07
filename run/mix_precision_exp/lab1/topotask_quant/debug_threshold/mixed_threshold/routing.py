"""Reuse the original TopoTask ranking, budgets and node-to-table routing."""
import importlib.util
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
PTQ = HERE.parent
TOPO = PTQ.parent / 'debug_param'
POLICY_PATH = PTQ.parent / 'debug_threshold/policy.py'


def _module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


_policy = _module('ptq_mixed_original_policy', POLICY_PATH)
_topology = _module('ptq_mixed_original_topology', TOPO/'topology.py')
_fusion = _module('ptq_mixed_original_fusion', TOPO/'fusion.py')
ALPHA_PERCENTAGES = _policy.ALPHA_PERCENTAGES
assign_precisions = _policy.assign_precisions


def read_json(path):
    return json.loads(Path(path).read_text())


def make_routes(context, progress):
    import numpy as np
    import torch
    describe_graph = _topology.describe_graph
    fusion_scores = _fusion.fusion_scores

    task = context['task']
    name = task.task
    norm_dir = 'cora_node_fusion' if name == 'cora_node' else 'five_tasks_test_search_20261117/' + name
    norm_path = TOPO / 'results' / norm_dir / 'normalization.json'
    norm = read_json(norm_path)
    degrees = torch.as_tensor(task.degree).cpu().numpy()
    if norm['global_degree_scale'] != max(1, degrees.max()):
        raise ValueError('Historical global degree scale differs')
    graphs = context['graph_repeats'][0]
    routes, totals = [], {a: {} for a in ALPHA_PERCENTAGES}
    for i in range(len(graphs)):
        desc = describe_graph(graphs[i], int(task.graph.num_nodes), degrees)
        scores = fusion_scores(desc, norm['global_degree_scale'], norm['local_degree_scale'], 0.5, 0.5)
        variants = []
        for alpha in ALPHA_PERCENTAGES:
            codes, stats = assign_precisions(desc, scores, alpha)
            variants.append(codes)
            for key, value in stats.items():
                if key != 'alpha_percent':
                    totals[alpha][key] = totals[alpha].get(key, 0) + value
        routes.append((desc['ordinary_rows'], np.stack(variants)))
        if i % 2000 == 0 or i + 1 == len(graphs):
            progress('ranking', queries_done=i + 1, queries_total=len(graphs))
    expected = sum(s['sampled_node_occurrences'] for s in context['source']['statistics'][0])
    if any(s['total_node_occurrences'] != expected for s in totals.values()):
        raise ValueError('Routing changes the ordinary vertex population')
    metadata = dict(normalization_path=str(norm_path), normalization=norm,
                    ranking='(1 + 0.5*d_global/D_global + 0.5*d_local/D_local)/sqrt(step)',
                    unreachable_score=0, tie_break='ascending original ID',
                    allocation='top ceil(alpha*unique_IDs), bottom floor(alpha*unique_IDs)',
                    counts=totals)
    return routes, metadata

def make_collate(context, routes, alpha_index, table_size, node_count, device, table):
    import numpy as np
    import torch
    cursor = 0
    offsets = np.array([table_size, 0, table_size + node_count], dtype=np.int64)

    def collate(items):
        nonlocal cursor
        batch = context['collate_fn'](items)
        ids = torch.as_tensor(batch.x).reshape(-1).long().clone()
        original = ids.clone()
        for local, start in enumerate(batch.ptr[:-1].tolist()):
            positions, variants = routes[cursor + local]
            positions = torch.from_numpy(positions + start)
            if not bool((ids[positions] < node_count).all()):
                raise ValueError('Routing selected an auxiliary row')
            ids[positions] += torch.from_numpy(offsets[variants[alpha_index]])
        batch.x = ids.reshape(-1, 1)
        # Check lookup remapping against direct feature assignment on the first
        # real batch, including preservation of every auxiliary and edge row.
        if cursor == 0:
            hydrated = context['ev'].hydrate_batch(batch, table, device)
            expected = table[original.to(device)].clone()
            for local, start in enumerate(batch.ptr[:-1].tolist()):
                positions, variants = routes[local]
                positions = torch.from_numpy(positions + start).to(device)
                codes = variants[alpha_index]
                for code, offset in enumerate(offsets):
                    mask = torch.from_numpy(codes == code).to(device)
                    pos = positions[mask]
                    expected[pos] = table[original.to(device)[pos] + int(offset)]
            edge_ids = torch.as_tensor(batch.edge_attr).reshape(-1).long().to(device)
            if not torch.equal(hydrated.x, expected) or not torch.equal(hydrated.edge_attr, table[edge_ids]):
                raise ValueError('Feature remapping verification failed')
        cursor += len(items)
        return batch

    return collate
