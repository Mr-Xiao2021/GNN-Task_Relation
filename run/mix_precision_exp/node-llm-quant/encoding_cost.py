"""Count the same padded DistilBERT operations without touching layer forwards."""
from collections import Counter
from contextlib import contextmanager


@contextmanager
def measure_encoding_cost(quantizer):
    """Count each actual self-attention batch, including its padding positions."""
    cost = Counter()
    linears = list(quantizer.linears.values())
    attentions = list(quantizer.attentions.values())
    # 一个 token 会经过每层的六个 Linear。先汇总它经过的输入维数和参与点积的权重个数，
    # 接下来乘以每批实际处理的 token 位置数，就得到整批的元素数和乘加次数。
    input_width = sum(layer.in_features for layer in linears)
    linear_parameters = sum(layer.in_features * layer.out_features for layer in linears)
    attention_width = sum(layer.dim for layer in attentions)
    heads = sum(layer.n_heads for layer in attentions)

    def count_batch(module, args, kwargs):
        abits, wbits = quantizer.abits, quantizer.wbits
        batch, length = kwargs["attention_mask"].shape
        # length 是这一批补齐后的长度。矩阵乘法也会处理补齐位置，所以按整个矩阵的形状计数。
        rows = batch * length
        linear_inputs = rows * input_width
        linear_macs = rows * linear_parameters
        # 每条文本有 length × length 个查询与键的组合。QK 和 PV 各做一次矩阵乘法，
        # attention_width 已汇总各层所有头的维数，因此下式给出其中一次的乘加次数。
        pairs = rows * length
        attention_macs = pairs * attention_width
        # 除了各 Linear 的输入，Q、K、V 各量化一次，每个头的概率矩阵 P 也量化一次。
        activation_elements = linear_inputs + 3 * rows * attention_width + pairs * heads
        # BitOps 将每次乘加按两个操作数的位宽计价。例如 A8W4 的 Linear 按 8×4，
        # 注意力的 QK 和 PV 两端都是激活，按 8×8。这是理论开销，实际耗时需计时测量。
        linear_bitops = linear_macs * abits * wbits
        attention_bitops = attention_macs * abits * abits
        cost.update(
            explicit_balance_input_elements=linear_inputs,
            dynamic_scale_rows=rows * len(linears),
            dynamic_scale_reduction_elements=linear_inputs,
            activation_elements=activation_elements, activation_bits=activation_elements * abits,
            linear_macs=linear_macs, qk_macs=attention_macs, pv_macs=attention_macs,
            linear_bitops=linear_bitops, qk_bitops=attention_bitops, pv_bitops=attention_bitops,
            macs=linear_macs + 2 * attention_macs, bitops=linear_bitops + 2 * attention_bitops,
        )

    with quantizer.transformer.register_forward_pre_hook(count_batch, with_kwargs=True):
        yield cost
