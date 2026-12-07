"""RGAT model factory sharing the established six-task classifier/readout.

Only the message-passing convolution changes from RGCN to RGAT. The existing
node/edge input projection, layer BatchNorm, JK behavior, and ClassNode scoring
MLP are reused. No Transformer is instantiated by this module.
"""

from gp.nn.layer.pyg import RGATEdgeConv
from models.model import BinGraphAttModel, BinGraphModel, PyGRGCNEdge


class PyGRGATEdge(PyGRGCNEdge):
    """The existing multilayer graph driver with RGAT convolution layers."""

    def __init__(self, num_layers, num_rels, inp_dim, out_dim, drop_ratio=0.0,
                 JK="last", batch_norm=True, heads=8, share_att=False,
                 add_self_loops=False):
        if inp_dim != out_dim:
            raise ValueError("RGATEdgeConv currently requires equal input/output dimensions")
        if heads < 1 or inp_dim % heads:
            raise ValueError("RGAT feature dimension must be divisible by heads")
        if num_layers < 1:
            raise ValueError("RGAT needs at least one layer")
        # The superclass calls build_layers() during construction. These scalar
        # settings must therefore exist before its first convolution is built.
        self.rgat_heads = int(heads)
        self.rgat_share_att = bool(share_att)
        self.rgat_add_self_loops = bool(add_self_loops)
        super().__init__(num_layers, num_rels, inp_dim, out_dim,
                         drop_ratio=drop_ratio, JK=JK, batch_norm=batch_norm)

    def _build_rgat_layer(self):
        return RGATEdgeConv(
            self.inp_dim, self.out_dim, self.num_rels, aggr="sum",
            heads=self.rgat_heads, share_att=self.rgat_share_att,
            add_self_loops=self.rgat_add_self_loops,
        )

    def build_input_layer(self):
        return self._build_rgat_layer()

    def build_hidden_layer(self):
        return self._build_rgat_layer()


def build_model(params, device):
    """Build the RGAT counterpart of run.cora_node_train.build_model.

    Current training uses cached ST features with rwpe=None, six 768-wide
    layers, five structural relation types and eight independent heads.
    """
    rwpe = getattr(params, "rwpe", None)
    if rwpe is not None:
        raise ValueError("This RGAT offline-feature training factory requires rwpe=None")
    dimension = int(getattr(params, "emb_dim", 768))
    layers = int(getattr(params, "num_layers", 6))
    heads = int(getattr(params, "heads", 8))
    dropout = float(getattr(params, "dropout", 0.0))
    jk = getattr(params, "JK", "last")
    if jk not in {"last", "sum", "mean", "none"}:
        raise ValueError(f"Unsupported JK mode: {jk}")
    share_att = bool(getattr(params, "share_att", False))
    add_self_loops = bool(getattr(params, "add_self_loops", False))
    gnn = PyGRGATEdge(
        layers, 5, dimension, dimension, drop_ratio=dropout, JK=jk,
        heads=heads, share_att=share_att, add_self_loops=add_self_loops,
    )
    wrapper = BinGraphAttModel if jk == "none" else BinGraphModel
    model = wrapper(
        model=gnn, llm_name=getattr(params, "llm_name", "ST"),
        outdim=dimension, task_dim=1, add_rwpe=None, dropout=dropout,
    ).to(device)
    model.architecture_config = dict(
        backend="RGAT", convolution="RGATEdgeConv", num_layers=layers,
        num_relations=5, emb_dim=dimension, heads=heads,
        head_dim=dimension // heads, share_att=share_att,
        add_self_loops=add_self_loops, JK=jk, dropout=dropout,
        batch_norm=True, rwpe=None, llm_name=getattr(params, "llm_name", "ST"),
        parameter_count=sum(p.numel() for p in model.parameters()),
    )
    return model
