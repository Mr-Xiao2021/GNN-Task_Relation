"""Restore frozen mixed-threshold inference inputs from the migrated fixed graph files."""
from pathlib import Path
from types import SimpleNamespace

import torch

from ofa_datasets import OFA_collater
from run.mix_precision_exp.lab1.select_quant.code.multitask import evaluate
from run.mix_precision_exp.lab3 import data, rgat_data
from run.rgat_train.model import build_model as build_rgat


def load_rgcn(params, device):
    from run.cora_node_train import build_model
    model = build_model(params, device)
    checkpoint = data._load(params.checkpoint)
    model.load_state_dict(checkpoint['model'], strict=True)
    return model.float().eval().requires_grad_(False)


def load_inputs(task_name, device, threads=2, progress_callback=None):
    """Return the test graphs, FP32 feature groups, degrees and frozen RGAT model."""
    if task_name not in data.TASKS or threads < 1:
        raise ValueError('Unknown task or invalid evaluation thread count')
    if progress_callback:
        progress_callback({'stage': 'loading_fixed_inputs'})
    torch.set_num_threads(threads)
    torch.set_float32_matmul_precision('highest')
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False

    # This reader also verifies the RGCN inputs, all graph shards, splits, degree
    # vector, original vertex ordering and the RGAT training/weights registry.
    bundle = rgat_data.load_task(task_name)
    config, actual = bundle['config'], bundle['provenance']
    graphs = bundle['graph_repeats']
    if len(graphs) != 1 or config['query_count'] != len(graphs[0]):
        raise ValueError('Fixed inputs must cover one complete test repeat')
    sampling = dict(task=task_name, sampling_sha256=config['sampling_sha256'],
                    repeats=len(graphs), test_queries_per_repeat=len(graphs[0]),
                    input_config=actual['config'], fixed_graphs=actual['sampling'])

    vertices = data._load(config['launch']['vertices'])
    degree = torch.as_tensor(vertices['degree'])
    sizes = actual['features']['group_sizes']
    if degree.shape != (sizes[0],) or evaluate._tensor_sha256(degree) != config['original']['degree_sha256']:
        raise ValueError('Degree vector differs from the fixed vertex ordering')
    membership, _ = evaluate.degree_bins(degree, 'rank')
    if evaluate._tensor_sha256(membership) != config['node_to_bin_sha256'] or len(config['statistics']) != 10:
        raise ValueError('Degree groups differ from the fixed inference inputs')
    params = dict(vertices['params'])
    params.update(config['original']['architecture_sampling'])
    params.update(task=task_name, eval_batch_size=bundle['params'].eval_batch_size,
                  metric_name=bundle['params'].metric_name, checkpoint=Path(actual['fixed_input_rgcn_checkpoint']['path']))
    model = build_rgat(bundle['params'], device)
    if model.architecture_config != actual['architecture']:
        raise ValueError('Loaded RGAT architecture differs from the registered checkpoint')
    model.load_state_dict(bundle['state'], strict=True)
    del bundle['features']
    fp32_payload = torch.load(actual['features']['path'], map_location='cpu', weights_only=False, mmap=True)
    if progress_callback:
        progress_callback({'stage': 'fixed_inputs_verified'})
    return dict(params=SimpleNamespace(**params), ev=evaluate, graph_repeats=graphs,
                checkpoint_path=actual['checkpoint']['path'], model=model.float().eval().requires_grad_(False),
                task=SimpleNamespace(task=task_name, degree=degree, graph=SimpleNamespace(num_nodes=sizes[0])),
                caches={'fp32': fp32_payload}, collate_fn=OFA_collater(),
                manifest={'features': {'fp32': actual['features']}}, actual_inputs=actual,
                source={'source_metadata': sampling, 'statistics': [config['statistics']]})
