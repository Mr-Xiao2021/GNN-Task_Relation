"""Restore the published balanced Transformer state and encode node texts."""
import hashlib
import json
from pathlib import Path

def setup_inference(reference, device):
    import torch
    from gp.utils.utils import set_random_seed
    from utils import SentenceEncoder

    # reference 来自同一任务的 FP32 缓存。沿用生成基准时的分批大小和截断长度，
    # 避免同一段节点文本在比较精度时被截成另一段。
    set_random_seed(reference["seed"])
    # 舍入到低位刻度后仍做 FP32 乘加。关闭 TF32，避免矩阵乘法再引入一层精度差异。
    torch.set_float32_matmul_precision("highest")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    encoder = SentenceEncoder("ST", batch_size=reference["encode_batch_size"],
                              max_length=reference["max_length"],
                              cache_dir=str(Path(__file__).resolve().parents[3] / "cache_data/model"))
    encoder.device = torch.device(device)
    encoder.model.to(encoder.device).float().eval()
    # 同名模型也可能有不同权重。按固定顺序核对张量名称、形状、类型和内容，
    # 确认与基准一致后，调用方才会装入这套权重对应的量化尺度。
    weights = hashlib.sha256()
    for name, value in sorted(encoder.model.state_dict().items()):
        tensor = value.detach().cpu().contiguous()
        weights.update(json.dumps([name, str(tensor.dtype), list(tensor.shape)]).encode())
        weights.update(tensor.reshape(-1).view(torch.uint8).numpy().tobytes())
    if weights.hexdigest() != reference["model_weights_sha256"]:
        raise ValueError("Transformer weights differ from the FP32 encoder")
    return encoder


def install_effective_state(quantizer, state):
    """Apply the stored per-layer input scales and post-balancing weight scales."""
    # 每切换一档精度调用一次。该档所有节点复用同一套均衡因子和量化权重。
    quantizer.install_effective_state(state)
