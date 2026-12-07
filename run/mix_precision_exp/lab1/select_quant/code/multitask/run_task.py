"""Restore the original task graph and supervision for cached-feature evaluation."""
import hashlib
import importlib
from pathlib import Path

def file_hash(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def restore_task(params, root, task_type=None):
    """Reuse original graph builders, exact saved supervision and local Arxiv text."""
    import numpy as np
    import torch
    if task_type is None:
        from run.mix_precision_exp.lab1.select_quant.code.tasks import TaskData as task_type
    source = None
    if params.task == 'arxiv':
        text_path = root / 'cache_data/arxiv/ST/processed/texts.pkl'
        if not text_path.is_file():
            raise FileNotFoundError(f'Original offline Arxiv text cache is required: {text_path}')
        stored = torch.load(text_path, map_location='cpu', weights_only=False)
        if not isinstance(stored, (list, tuple)) or len(stored) != 5:
            raise ValueError('Invalid original Arxiv text groups')
        module = importlib.import_module('data.single_graph.arxiv.gen_data')
        original = module.get_node_feature
        # get_data still constructs the original graph, labels, prompts and text ordering.
        # Replace only its unconditional HTTP read with the saved original node strings.
        module.get_node_feature = lambda path: np.asarray(stored[0], dtype=object)
        try:
            task = task_type(params.task, root, params.seed)
        finally:
            module.get_node_feature = original
        if len(task.texts) != len(stored) or any(list(a) != list(b) for a, b in zip(task.texts, stored)):
            raise ValueError('Reconstructed Arxiv texts differ from the saved original texts')
        source = {'path': str(text_path), 'sha256': file_hash(text_path),
                  'validation': 'all five generated text groups match saved original text exactly'}
    else:
        task = task_type(params.task, root, params.seed)

    if task.metric == 'auc':
        if params.saved_negative_edges is None:
            raise ValueError('Link task requires checkpoint metadata with fixed negative edges')
        task.split = params.saved_split
        task.negative_edges = params.saved_negative_edges
        for split, indices in task.split.items():
            if torch.as_tensor(task.negative_edges[split]).shape != (len(indices), 2):
                raise ValueError(f'Invalid fixed negative edges for {split}')
        task.topology = task.graph.edge_index[:, torch.as_tensor(task.split['train']).long()]
        task.degree = torch.bincount(task.topology.flatten(), minlength=task.graph.num_nodes)
    else:
        for split, indices in task.split.items():
            if not torch.equal(torch.as_tensor(indices).reshape(-1),
                               torch.as_tensor(params.saved_split[split]).reshape(-1)):
                raise ValueError(f'{params.task}: {split} differs from checkpoint supervision')
    task.offline_text_source = source
    return task


if __name__ == '__main__':
    import runpy
    import sys

    # Running this helper directly uses the same published caches as the main entry.
    code = Path(__file__).resolve().parents[1]
    sys.path.insert(0, str(code))
    runpy.run_path(str(code / 'experiment.py'), run_name='__main__')
