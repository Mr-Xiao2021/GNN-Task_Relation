"""CPU smoke check: real six-layer RGAT gradients and checkpoint round-trip.

Each relation has two incoming neighbors for every vertex, so every attention
head has a nontrivial softmax. In real prompt graphs, single-neighbor relation
groups can legitimately produce zero attention gradients.
"""
import json
import os
from pathlib import Path
import sys
from types import SimpleNamespace

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))
os.environ.setdefault("TRITON_CACHE_DIR", str(HERE / "checks" / "triton"))
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
os.environ.setdefault("WANDB_MODE", "disabled")

import torch
from torch_geometric.data import Data
from gp.nn.layer.pyg import RGATEdgeConv
from run.rgat_train.model import build_model


def main():
    torch.set_num_threads(2)
    torch.manual_seed(20261119)
    params = SimpleNamespace(emb_dim=768, num_layers=6, heads=8, dropout=0.0,
                             JK="last", rwpe=None, llm_name="ST",
                             share_att=False, add_self_loops=False)
    model = build_model(params, torch.device("cpu"))
    assert len(model.model.conv) == 6
    assert all(isinstance(layer, RGATEdgeConv) for layer in model.model.conv)
    n = 12
    edges, types = [], []
    for relation in range(5):
        for dst in range(n):
            for offset in (1, 2):
                edges.append(((dst + offset + relation) % n, dst))
                types.append(relation)
    graph = Data(
        x=torch.randn(n, 768), edge_attr=torch.randn(len(edges), 768),
        edge_index=torch.tensor(edges, dtype=torch.long).T.contiguous(),
        edge_type=torch.tensor(types, dtype=torch.long),
        true_nodes_mask=torch.tensor([False] * 6 + [True] * 6),
    )
    model.train()
    logits = model(graph.clone())
    assert logits.shape == (6, 1)
    targets = torch.tensor([0, 1, 0, 1, 0, 1], dtype=torch.float32).reshape(-1, 1)
    loss = torch.nn.functional.binary_cross_entropy_with_logits(logits, targets)
    assert torch.isfinite(loss)
    loss.backward()
    checks = []
    for index, layer in enumerate(model.model.conv):
        assert layer.att.shape == (5, 8, 96)
        for label, parameter in (("att", layer.att),
                                 ("lin_edge.weight", layer.lin_edge.weight),
                                 ("lin_edge.bias", layer.lin_edge.bias)):
            gradient = parameter.grad
            assert gradient is not None and torch.isfinite(gradient).all(), (index, label)
            assert gradient.abs().sum() > 0, (index, label)
            record = dict(layer=index, parameter=label, shape=list(parameter.shape),
                          gradient_l1=float(gradient.abs().sum()))
            if label == "att":
                head_norms = gradient.abs().sum(dim=-1)
                assert torch.all(head_norms > 0), (index, head_norms)
                record["minimum_relation_head_gradient_l1"] = float(head_norms.min())
            checks.append(record)
    for name, parameter in model.named_parameters():
        assert parameter.grad is not None and torch.isfinite(parameter.grad).all(), name
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-4)
    before = model.model.conv[0].att.detach().clone()
    optimizer.step()
    assert not torch.equal(before, model.model.conv[0].att)
    model.eval()
    with torch.no_grad():
        expected = model(graph.clone())
    # load_state_dict validates the exact saved parameter namespace without
    # writing a temporary 100-MiB checkpoint just for a reversible smoke check.
    restored = build_model(params, torch.device("cpu"))
    restored.load_state_dict(model.state_dict(), strict=True)
    restored.eval()
    with torch.no_grad():
        actual = restored(graph.clone())
    assert torch.equal(expected, actual)
    # A missing relation is normal in small sampled batches. It must work in
    # evaluation without requiring any message for that relation.
    mask = graph.edge_type == 0
    sparse_graph = graph.clone()
    sparse_graph.edge_index = graph.edge_index[:, mask]
    sparse_graph.edge_type = graph.edge_type[mask]
    sparse_graph.edge_attr = graph.edge_attr[mask]
    with torch.no_grad():
        sparse_logits = model(sparse_graph)
    assert sparse_logits.shape == (6, 1) and torch.isfinite(sparse_logits).all()
    output = dict(status="passed", architecture=model.architecture_config,
                  input_nodes=n, input_edges=len(edges), output_shape=list(logits.shape),
                  loss=float(loss), optimizer_updates_attention=True,
                  state_dict_round_trip_exact=True, empty_relations_eval=True,
                  torch_version=torch.__version__, gradients=checks)
    destination = HERE / "checks" / "model_cpu.json"
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(json.dumps(output, indent=2) + "\n")
    print(json.dumps({k: v for k, v in output.items() if k != "gradients"}), flush=True)


if __name__ == "__main__":
    main()
