"""Compare the same 100-token Cora vertex in two real, differently padded batches."""
import json
from pathlib import Path
import sys

import torch
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
sys.path.insert(0, str(ROOT))
from models.model import LLMModel


def differences(left, right):
    a = left.double()
    b = right.double()
    delta = (a - b).abs()
    return {
        "shape": list(a.shape), "equal": torch.equal(left, right),
        "number_different": (delta != 0).sum().item(),
        "max_abs": delta.max().item(), "mean_abs": delta.mean().item(),
        "cosine_flattened": F.cosine_similarity(a.flatten(), b.flatten(), dim=0).item(),
    }


def main():
    torch.set_float32_matmul_precision("high")
    model = LLMModel("ST", quantization=False, peft=False,
                     cache_dir=str(ROOT / "cache_data/model"), max_length=500).cuda().eval()
    groups = torch.load(ROOT / "cache_data/Cora/ST/processed/texts.pkl",
                        map_location="cpu", weights_only=False)
    ids = [2579, 332, 503]
    texts = [groups[0][node_id] for node_id in ids]
    tok = model.tokenizer
    lengths = [len(row) for row in tok(texts, truncation=False)["input_ids"]]
    assert lengths == [100, 400, 500] and tok.padding_side == "right"
    cases = {}
    with torch.inference_mode():
        for name, companion, padding in [
            ("width400", 1, "longest"), ("width500", 2, "longest"),
            ("width500_same_companion400", 1, "max_length"), ("width400_repeat", 1, "longest")
        ]:
            tokens = tok([texts[0], texts[companion]], padding=padding, truncation=True,
                         max_length=500, return_tensors="pt").to("cuda")
            assert tokens["attention_mask"].sum(1).tolist() == [100, lengths[companion]]
            assert tokens["attention_mask"][0, :100].all() and not tokens["attention_mask"][0, 100:].any()
            hidden, _ = model.encode(tokens, pooling=False)
            # This is the same pooling method used by model.encode(..., pooling=True).
            pooled = model.pooling(hidden, tokens)
            cases[name] = (tokens["input_ids"][0, :100].cpu(), hidden[0, :100].cpu(), pooled[0].cpu())
    comparisons = {}
    for label, left, right in [
        ("asked_400_vs_500", "width400", "width500"),
        ("only_padding_changes", "width400", "width500_same_companion400"),
        ("only_companion_changes", "width500_same_companion400", "width500"),
        ("repeat_identical_batch", "width400", "width400_repeat")
    ]:
        a, b = cases[left], cases[right]
        assert torch.equal(a[0], b[0])
        comparisons[label] = {"left": left, "right": right, "same_100_input_ids": True,
                              "valid_last_hidden": differences(a[1], b[1]),
                              "sentence_embedding": differences(a[2], b[2])}
    result = {"model": model.model.config._name_or_path, "eval": not model.training,
              "tokenizer": type(tok).__name__, "device": torch.cuda.get_device_name(),
              "dtype": str(next(model.parameters()).dtype), "torch": str(torch.__version__),
              "matmul_precision": torch.get_float32_matmul_precision(), "cora_node_ids": ids,
              "token_lengths_including_special": lengths, "comparisons": comparisons}
    output = json.dumps(result, indent=2)
    (HERE / "result.json").write_text(output + "\n")
    print(output)


if __name__ == "__main__":
    main()
