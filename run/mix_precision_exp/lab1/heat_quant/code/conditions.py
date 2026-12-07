"""HEAT precision pairs with a configurable share of high precision nodes."""

PAIRS = {
    'a8w8_a8w4': ('a8w8', 'a8w4'),
    'a8w8_a4w4': ('a8w8', 'a4w4'),
    'a8w4_a4w4': ('a8w4', 'a4w4'),
}
CONDITIONS = ('fp32', *PAIRS)
ALPHAS = tuple(range(10, 101, 10))


def high_precision_mask(node_to_bin, alpha=10):
    """Select the first alpha/10 original balanced global degree groups."""
    import torch
    if alpha not in ALPHAS:
        raise ValueError('Alpha must be a multiple of 10 between 10 and 100')
    if (not torch.is_tensor(node_to_bin) or node_to_bin.ndim != 1
            or node_to_bin.dtype not in (torch.int32, torch.int64)
            or bool(((node_to_bin < 0) | (node_to_bin >= 10)).any())):
        raise ValueError('Invalid original 10-group node assignment')
    return node_to_bin < alpha // 10


def feature_table(fp32, ordinary, node_to_bin, condition, alpha=10):
    import torch
    if condition not in PAIRS:
        raise ValueError('Expected one of the three HEAT pairs: ' + condition)
    nodes = len(node_to_bin)
    if node_to_bin.ndim != 1 or nodes > len(fp32):
        raise ValueError('Invalid ordinary-node degree bins')
    mask = high_precision_mask(node_to_bin, alpha)
    high, low = PAIRS[condition]
    for precision in (high, low):
        values = ordinary[precision]
        if values.dtype != torch.float32 or values.shape != fp32[:nodes].shape:
            raise ValueError('Invalid ordinary-node features: ' + precision)
    table = fp32.clone()
    table[:nodes] = ordinary[low].to(table.device)
    selected = mask.nonzero(as_tuple=True)[0]
    table[selected.to(table.device)] = ordinary[high][selected].to(table.device)
    if not torch.equal(table[nodes:], fp32[nodes:]):
        raise AssertionError('Auxiliary FP32 features changed')
    return table
