"""CPU-only integration test using a deterministic fake sentence encoder."""
from collections import Counter
import importlib.util
from pathlib import Path
from types import ModuleType, SimpleNamespace
import sys
import tempfile

import torch


HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location("lab1_encode", HERE / "encode.py")
encode = importlib.util.module_from_spec(spec)
spec.loader.exec_module(encode)
calls = Counter()


class Config:
    _name_or_path = "cpu-test-encoder"

    def to_dict(self):
        return {"dim": 3, "model_type": "test"}


class Backbone(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.weight = torch.nn.Parameter(torch.arange(3, dtype=torch.float32))
        self.config = Config()
        self.precision = 32


class Tokenizer:
    special_tokens_map = {"pad_token": "[PAD]"}
    padding_side = "right"
    truncation_side = "right"
    model_max_length = 500

    def get_vocab(self):
        return {"[PAD]": 0, "node": 1}


class Wrapper(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.model = Backbone()
        self.tokenizer = Tokenizer()


class Encoder:
    def __init__(self):
        self.model = Wrapper()
        self.max_length = 500
        self.batch_size = 2
        self.group_calls = 0

    def encode(self, texts):
        self.group_calls += 1
        calls["encode"] += 1
        bit = self.model.model.precision
        return torch.tensor([[len(t), float(bit), 1.0] for t in texts])

    def flush_model(self):
        calls["flush"] += 1
        self.model = None


def setup_inference(params):
    calls["setup"] += 1
    return torch.device("cpu"), Encoder()


class Quantizer:
    def __init__(self, model):
        calls["wrapper"] += 1
        # In the first run native FP32 must have encoded both groups already.
        if calls["wrapper"] == 1:
            assert calls["encode"] == 2
        self.model = model
        self.cost = Counter()
        self.record_cost = False

    def make_state(self, statistics, abits, wbits):
        return {"abits": abits, "wbits": wbits, "scale": statistics["scale"]}

    def configure(self, state):
        self.model.precision = state["abits"]


def calibrate(encoder, quantizer, texts, node_ids):
    calls["calibrate"] += 1
    assert node_ids.tolist() == [0, 1, 2]
    corpus = [text for group in texts for text in group]
    encoder.encode(corpus)
    encoder.encode(corpus)
    return {"scale": torch.tensor(1.0)}


for name, attributes in {
    "models.heat_quant": {"STQuantizer": Quantizer},
    "run.eval.eval_utils": {"setup_inference": setup_inference},
    "run.qat.experiment": {"calibrate": calibrate},
}.items():
    module = ModuleType(name)
    vars(module).update(attributes)
    sys.modules[name] = module


def main():
    params = SimpleNamespace(task="cora_node", llm_name="ST", device="cpu", emb_dim=3, seed=1)
    task = SimpleNamespace(task="cora_node", graph=SimpleNamespace(num_nodes=3),
                           fields=("node_text_feat", "aux"),
                           texts=[["one", "second", "third"], ["auxiliary"]])
    events = []
    with tempfile.TemporaryDirectory(prefix="lab1-encode-cpu-") as tmp:
        root = Path(tmp)
        result = encode.encode_all(params, task, root, events.append)
        assert set(result) == set(encode.PRECISIONS)
        assert calls["calibrate"] == 1 and calls["wrapper"] == 1
        assert calls["flush"] == 1
        for precision, (abits, wbits) in encode.PRECISIONS.items():
            assert all(torch.all(group[:, 1] == abits) for group in result[precision]["features"])
            assert (root / precision / "cora" / "cora_node.pt").is_file()
            assert result[precision]["metadata"]["wbits"] == wbits
        old_calls = calls["encode"]
        reused = encode.encode_all(params, task, root)
        assert calls["encode"] == old_calls and calls["calibrate"] == 1
        assert torch.equal(reused["a4w4"]["features"][0], result["a4w4"]["features"][0])

        task.texts[0][0] = "different text"
        try:
            encode.encode_all(params, task, root)
            raise AssertionError("Text mismatch was accepted")
        except ValueError as error:
            assert "identity mismatch" in str(error)
        task.texts[0][0] = "one"

        # An interrupted run with one absent precision reuses shared statistics.
        (root / "a4w4" / "cora" / "cora_node.pt").unlink()
        partial = encode.encode_all(params, task, root)
        assert calls["calibrate"] == 1
        assert torch.equal(partial["a4w4"]["features"][0], result["a4w4"]["features"][0])

        with (root / "a8w8" / "cora" / "cora_node_quant_state.pt").open("ab") as handle:
            handle.write(b"corruption")
        try:
            encode.encode_all(params, task, root)
            raise AssertionError("Quantizer state mismatch was accepted")
        except ValueError as error:
            assert "quantization state" in str(error)
        assert calls["flush"] == calls["setup"]
        assert not list(root.rglob("*.tmp"))
    print("PASS: fresh caches, original FP32 ordering, all precision groups, reuse, "
          "partial resume, text/state mismatch rejection, cleanup, atomic saves")


if __name__ == "__main__":
    main()
