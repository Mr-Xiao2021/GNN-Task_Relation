"""Tests for aggregate timing on the existing offline encode path."""

from __future__ import annotations

import gc
import importlib.util
import io
import json
import sys
import tempfile
import unittest
import weakref
from pathlib import Path
from contextlib import redirect_stdout
from types import SimpleNamespace
from unittest.mock import patch

import torch
from torch import nn


PROJECT_ROOT = Path(__file__).resolve().parents[3]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from models.transformer_profiler import AggregateTransformerProfiler  # noqa: E402


class ToyBertSelfAttention(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.query = nn.Linear(width, width)
        self.key = nn.Linear(width, width)
        self.value = nn.Linear(width, width)

    def forward(self, hidden):
        return (self.query(hidden) + self.key(hidden) + self.value(hidden)) / 3.0


class ToyBertAttention(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.self = ToyBertSelfAttention(width)
        self.dense = nn.Linear(width, width)
        self.norm = nn.LayerNorm(width)

    def forward(self, hidden):
        return self.norm(self.dense(self.self(hidden)) + hidden)


class ToyBertIntermediate(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.dense = nn.Linear(width, width * 2)

    def forward(self, hidden):
        return torch.nn.functional.gelu(self.dense(hidden))


class ToyBertOutput(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.dense = nn.Linear(width * 2, width)
        self.norm = nn.LayerNorm(width)

    def forward(self, hidden, residual):
        return self.norm(self.dense(hidden) + residual)


class ToyBertLayer(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.attention = ToyBertAttention(width)
        self.intermediate = ToyBertIntermediate(width)
        self.output = ToyBertOutput(width)

    def forward(self, hidden):
        attended = self.attention(hidden)
        return self.output(self.intermediate(attended), attended)


class ToyBertModel(nn.Module):
    def __init__(self, width=8, layers=2):
        super().__init__()
        self.config = SimpleNamespace(model_type="bert", num_hidden_layers=layers)
        self.embeddings = nn.Embedding(32, width)
        self.encoder = nn.Module()
        self.encoder.layer = nn.ModuleList([ToyBertLayer(width) for _ in range(layers)])

    def forward(self, input_ids):
        hidden = self.embeddings(input_ids)
        for layer in self.encoder.layer:
            hidden = layer(hidden)
        return hidden


class ToyDistilAttention(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.q_lin = nn.Linear(width, width)
        self.k_lin = nn.Linear(width, width)
        self.v_lin = nn.Linear(width, width)
        self.out_lin = nn.Linear(width, width)

    def forward(self, hidden):
        mixed = self.q_lin(hidden) + self.k_lin(hidden) + self.v_lin(hidden)
        return self.out_lin(mixed)


class ToyDistilFFN(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.lin1 = nn.Linear(width, width * 2)
        self.lin2 = nn.Linear(width * 2, width)

    def forward(self, hidden):
        return self.lin2(torch.nn.functional.gelu(self.lin1(hidden)))


class ToyDistilLayer(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.attention = ToyDistilAttention(width)
        self.ffn = ToyDistilFFN(width)

    def forward(self, hidden):
        hidden = hidden + self.attention(hidden)
        return hidden + self.ffn(hidden)


class ToyDistilBertModel(nn.Module):
    def __init__(self, width=8, layers=2):
        super().__init__()
        self.config = SimpleNamespace(model_type="distilbert", n_layers=layers)
        self.embeddings = nn.Embedding(32, width)
        self.transformer = nn.Module()
        self.transformer.layer = nn.ModuleList(
            [ToyDistilLayer(width) for _ in range(layers)]
        )

    def forward(self, input_ids):
        hidden = self.embeddings(input_ids)
        for layer in self.transformer.layer:
            hidden = layer(hidden)
        return hidden


class ToyLlamaAttention(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.q_proj = nn.Linear(width, width, bias=False)
        self.k_proj = nn.Linear(width, width, bias=False)
        self.v_proj = nn.Linear(width, width, bias=False)
        self.o_proj = nn.Linear(width, width, bias=False)

    def forward(self, hidden):
        mixed = self.q_proj(hidden) + self.k_proj(hidden) + self.v_proj(hidden)
        return self.o_proj(mixed)


class ToyLlamaMLP(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.gate_proj = nn.Linear(width, width * 2, bias=False)
        self.up_proj = nn.Linear(width, width * 2, bias=False)
        self.down_proj = nn.Linear(width * 2, width, bias=False)

    def forward(self, hidden):
        gated = torch.nn.functional.silu(self.gate_proj(hidden)) * self.up_proj(hidden)
        return self.down_proj(gated)


class ToyLlamaLayer(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.self_attn = ToyLlamaAttention(width)
        self.mlp = ToyLlamaMLP(width)

    def forward(self, hidden):
        hidden = hidden + self.self_attn(hidden)
        return hidden + self.mlp(hidden)


class ToyLlamaBackbone(nn.Module):
    def __init__(self, width=8, layers=2):
        super().__init__()
        self.embed_tokens = nn.Embedding(32, width)
        self.layers = nn.ModuleList([ToyLlamaLayer(width) for _ in range(layers)])

    def forward(self, input_ids):
        hidden = self.embed_tokens(input_ids)
        for layer in self.layers:
            hidden = layer(hidden)
        return hidden


class ToyLlamaForCausalLM(nn.Module):
    def __init__(self, width=8, layers=2):
        super().__init__()
        self.config = SimpleNamespace(model_type="llama", num_hidden_layers=layers)
        self.model = ToyLlamaBackbone(width, layers)
        self.lm_head = nn.Linear(width, 32, bias=False)

    def forward(self, input_ids):
        return self.lm_head(self.model(input_ids))


def load_offline_timing_module():
    path = PROJECT_ROOT / "exp" / "time_pipe" / "encode-gnn" / "offline_encode_gnn_time.py"
    spec = importlib.util.spec_from_file_location("offline_encode_gnn_time_test", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class OfflineEncodeTimingTest(unittest.TestCase):
    def test_copy_timer_keeps_pending_compute_outside_excluded_time(self):
        offline = load_offline_timing_module()
        clock = SimpleNamespace(now=0.0)

        def synchronize(_device):
            clock.now += 5.0  # Pending Transformer/pooling execution.

        class Embedding:
            device = torch.device("cuda:0")

            def cpu(self):
                clock.now += 2.0  # Actual blocking D2H copy.
                return "cpu result"

            def numel(self):
                return 6

            def element_size(self):
                return 4

        offline.utils = SimpleNamespace(synchronize=synchronize)
        timer = offline.OfflineEncodeTimer()
        with patch.object(offline.time, "perf_counter", side_effect=lambda: clock.now):
            self.assertEqual(timer.copy_to_cpu(Embedding()), "cpu result")
        self.assertEqual(clock.now, 7.0)
        self.assertEqual(timer.embedding_d2h_seconds, 2.0)
        self.assertEqual(timer.embedding_d2h_batches, 1)
        self.assertEqual(timer.embedding_d2h_bytes, 24)

    def test_replay_subtracts_copy_and_restores_encoder_on_failure(self):
        offline = load_offline_timing_module()
        clock = SimpleNamespace(now=0.0)
        offline.utils = SimpleNamespace(synchronize=lambda _device: None)
        previous = object()

        class Dataset:
            encoder = SimpleNamespace(_offline_encode_timer=previous)
            fail = False

            def text2feature(self, texts):
                timer = self.encoder._offline_encode_timer
                if not timer.include_embedding_transfer:
                    timer.embedding_d2h_seconds += 2.0
                    timer.embedding_d2h_batches += 2
                timer.tokenize_seconds += 1.0
                timer.tokenize_batches += 2
                clock.now += 7.0
                if self.fail:
                    raise RuntimeError("encoding failed")
                return torch.ones(len(texts), 2)

        dataset = Dataset()
        with tempfile.TemporaryDirectory() as directory:
            text_path = Path(directory) / "texts.pkl"
            torch.save(["first", "second"], text_path)
            jobs = [("toy", dataset, text_path)]
            profiler = SimpleNamespace(
                reset=lambda: None,
                summary=lambda: {"transformer_total_seconds": 0.25},
            )
            with patch.object(offline.time, "perf_counter", side_effect=lambda: clock.now):
                result = offline.time_global_offline_encode(
                    jobs, torch.device("cpu"), transformer_profiler=profiler
                )
                legacy = offline.time_global_offline_encode(
                    jobs, torch.device("cpu"), include_embedding_transfer=True
                )
                dataset.fail = True
                with self.assertRaisesRegex(RuntimeError, "encoding failed"):
                    offline.time_global_offline_encode(jobs, torch.device("cpu"))

        self.assertEqual(result["encode_seconds"], 5.0)
        self.assertEqual(result["encode_wall_seconds_including_transfer"], 7.0)
        self.assertEqual(result["embedding_d2h_seconds_excluded"], 2.0)
        self.assertEqual(result["embedding_d2h_batches_measured"], 2)
        self.assertEqual(legacy["encode_seconds"], 7.0)
        self.assertEqual(legacy["embedding_d2h_seconds_excluded"], 0.0)
        self.assertEqual(result["tokenize_seconds"], 1.0)
        self.assertEqual(result["tokenize_batches_measured"], 2)
        self.assertEqual(legacy["tokenize_seconds"], 1.0)
        self.assertIs(dataset.encoder._offline_encode_timer, previous)
        profile = result["transformer_profile"]
        self.assertEqual(profile["profiled_encode_wall_seconds"], 5.0)
        self.assertEqual(profile["profiled_encode_wall_seconds_including_transfer"], 7.0)
        self.assertEqual(profile["tokenize_seconds"], 1.0)
        self.assertEqual(profile["tokenize_percent_of_profiled_encode"], 20.0)

    def test_sentence_encoder_records_every_micro_batch_and_keeps_outputs(self):
        import utils as project_utils

        class Tokens(dict):
            def to(self, _device):
                return self

        class Model:
            def tokenizer(self, sentences, **_kwargs):
                return Tokens(values=torch.tensor([[len(s)] for s in sentences]))

            def encode(self, tokens, pooling):
                return tokens["values"].float(), None

        class Timer:
            def __init__(self):
                self.batch_sizes = []
                self.tokenize_batch_sizes = []

            def tokenize(self, tokenizer, texts, **kwargs):
                self.tokenize_batch_sizes.append(len(texts))
                return tokenizer(texts, **kwargs)

            def copy_to_cpu(self, embeddings):
                self.batch_sizes.append(len(embeddings))
                return embeddings.cpu()

        encoder = project_utils.SentenceEncoder.__new__(project_utils.SentenceEncoder)
        encoder.device = torch.device("cpu")
        encoder.batch_size = 2
        encoder.max_length = 500
        encoder.model = Model()
        texts = ["one", "second", "third", "four", "last"]
        timer = Timer()
        with patch.object(project_utils, "trange", side_effect=lambda *a, **k: range(*a)):
            reference = encoder.encode(texts)
            encoder._offline_encode_timer = timer
            actual = encoder.encode(texts)
        torch.testing.assert_close(actual, reference)
        self.assertEqual(actual.device.type, "cpu")
        self.assertEqual(timer.batch_sizes, [2, 2, 1])
        self.assertEqual(timer.tokenize_batch_sizes, [2, 2, 1])

    def test_tokenization_time_excludes_token_transfer(self):
        offline = load_offline_timing_module()
        clock = SimpleNamespace(now=0.0)

        class Tokens:
            def to(self, device):
                clock.now += 3.0
                return self

        def tokenizer(texts, **kwargs):
            self.assertEqual(texts, ["text"])
            self.assertEqual(kwargs["return_tensors"], "pt")
            clock.now += 1.0
            return Tokens()

        timer = offline.OfflineEncodeTimer()
        with patch.object(offline.time, "perf_counter", side_effect=lambda: clock.now):
            tokens = timer.tokenize(tokenizer, ["text"], return_tensors="pt")
            tokens.to("cuda:0")
        self.assertEqual(timer.tokenize_seconds, 1.0)
        self.assertEqual(timer.tokenize_batches, 1)
        self.assertEqual(clock.now, 4.0)

    def test_report_recomputes_ratios_from_corrected_repeats(self):
        offline = load_offline_timing_module()
        offline.utils = SimpleNamespace(normalize_task_names=lambda value: value)
        params = SimpleNamespace(
            task_names=["toy"], train_sample_size=-1, batch_num=-1, num_workers=0,
            llm_name="ST", emb_dim=2, num_layers=1, JK="last", rwpe=None,
            dropout=0.0, max_nodes_per_hop=10, seed=7, batch_size=2,
            llm_b_size=2, llm_max_length=500,
        )
        args = SimpleNamespace(
            split="test", loader_index=0, repeats=3, warmup_batches=0,
            encode_warmup_batches=0, checkpoint="toy.ckpt", skip_metric=True,
            include_embedding_transfer=False,
        )
        # median(wall - copy)=10 differs from median(wall)-median(copy)=11.
        encode_runs = [
            dict(
                encode_seconds=wall - copy,
                encode_wall_seconds_including_transfer=wall,
                embedding_d2h_seconds_excluded=copy,
                embedding_d2h_batches_measured=1, embedding_d2h_bytes_measured=8,
                tokenize_seconds=tokenize, tokenize_batches_measured=1,
                gpu_peak_allocated_bytes=None, gpu_peak_increment_bytes=None,
            )
            for wall, copy, tokenize in [(12, 2, 1), (20, 19, 2), (30, 9, 3)]
        ]
        graph_run = dict(
            gnn_seconds=2, gnn_core_seconds=1, other_seconds=8,
            pipeline_wall_seconds=10, downstream_device_seconds=2,
            loader_wait_seconds=7, device_transfer_seconds=1,
            measured_batches=1, measured_graphs=1, measured_nodes=2,
            measured_edges=2, output_values=1,
            gpu_peak_allocated_bytes=None, gpu_peak_increment_bytes=None,
        )
        model = nn.Module()
        model.model = nn.Linear(2, 1)
        output = io.StringIO()
        with redirect_stdout(output):
            offline.make_report(
                params=params, args=args, device=torch.device("cpu"),
                checkpoint_loaded=True, encoder_load_seconds=0, model_load_seconds=0,
                data_preparation_seconds=0,
                text_manifest=[dict(text_entries=2, text_leaf_groups=1,
                                    text_encoder_micro_batches=1)],
                warmed_texts=0, warmed_graph_batches=0,
                hop_settings=[dict(original_hops=2, effective_hops=2,
                                   max_nodes_per_hop=10)],
                encode_runs=encode_runs, transformer_profile=None,
                graph_runs=[graph_run] * 3, metric_report={}, model=model,
            )
        report = json.loads(output.getvalue())
        self.assertEqual(report["encode_seconds"], 10)
        self.assertEqual(report["profiled_total_seconds"], 20)
        self.assertEqual(report["encode_percent"], 50)
        self.assertEqual(report["gnn_percent"] + report["other_percent"], 50)
        self.assertEqual(report["tokenize_seconds"], 2)
        self.assertEqual(report["tokenize_percent_of_encode"], 20)
        self.assertEqual(report["timing_stats"]["tokenize_seconds"]["samples"], [1, 2, 3])
        self.assertEqual(report["runs"][1]["encode_seconds"], 1)


class AggregateTransformerProfilerTest(unittest.TestCase):
    def setUp(self):
        if not torch.cuda.is_available():
            self.skipTest("Aggregate Transformer profiling is CUDA-only")
        self.device = torch.device("cuda", torch.cuda.current_device())
        torch.manual_seed(7)

    def profile_once(self, model, input_ids):
        model.to(self.device).eval()
        input_ids = input_ids.to(self.device)
        reference = model(input_ids)
        profiler = AggregateTransformerProfiler(model, device=self.device).start()
        with torch.inference_mode():
            actual = model(input_ids)
        report = profiler.summary()
        profiler.close()
        torch.testing.assert_close(actual, reference)
        for module in model.modules():
            self.assertEqual(len(module._forward_hooks), 0)
            self.assertEqual(len(module._forward_pre_hooks), 0)
        return report

    def test_bert_aggregates_all_layers_without_per_layer_output(self):
        report = self.profile_once(
            ToyBertModel(layers=2),
            torch.randint(0, 32, (2, 5)),
        )
        self.assertEqual(report["calls"]["model_forward"], 1)
        self.assertEqual(report["calls"]["attention"], 2)
        self.assertEqual(report["calls"]["qkv_projection"], 6)
        self.assertEqual(report["calls"]["ffn"], 4)
        self.assertTrue(report["coverage_complete"])
        self.assertAlmostEqual(
            report["attention_seconds"],
            max(
                0.0,
                report["attention_inclusive_seconds"]
                - report["qkv_projection_seconds"],
            ),
        )
        self.assertNotIn("by_layer", report)
        self.assertNotIn("by_module", report)

    def test_distilbert_uses_one_ffn_target_per_layer(self):
        report = self.profile_once(
            ToyDistilBertModel(layers=2),
            torch.randint(0, 32, (1, 4)),
        )
        self.assertEqual(report["model_type"], "distilbert")
        self.assertEqual(report["calls"]["attention"], 2)
        self.assertEqual(report["calls"]["qkv_projection"], 6)
        self.assertEqual(report["calls"]["ffn"], 2)

    def test_llama_includes_full_model_forward_but_aggregates_layers(self):
        report = self.profile_once(
            ToyLlamaForCausalLM(layers=2),
            torch.randint(0, 32, (1, 4)),
        )
        self.assertEqual(report["model_type"], "llama")
        self.assertEqual(report["discovered_layers"], 2)
        self.assertEqual(report["calls"]["attention"], 2)
        self.assertEqual(report["calls"]["qkv_projection"], 6)
        self.assertEqual(report["calls"]["ffn"], 2)
        self.assertGreaterEqual(
            report["model_forward_seconds"],
            report["transformer_total_seconds"],
        )
        self.assertGreaterEqual(report["model_wrapper_or_head_seconds"], 0.0)

    def test_close_releases_model_references(self):
        model = ToyBertModel(layers=1).to(self.device)
        model_reference = weakref.ref(model)
        profiler = AggregateTransformerProfiler(model, device=self.device).start()
        profiler.close()
        self.assertIsNone(profiler.model)
        self.assertEqual(profiler.discovery["targets"], ())
        del model
        gc.collect()
        self.assertIsNone(model_reference())

    def test_offline_replay_still_calls_dataset_text2feature(self):
        offline = load_offline_timing_module()
        offline.utils = SimpleNamespace(synchronize=lambda _device: None)

        class FakeDataset:
            def __init__(self):
                self.received = []
                self.encoder = SimpleNamespace()

            def text2feature(self, texts):
                self.received.append(texts)
                return torch.ones(len(texts), 2)

        class FakeProfiler:
            def __init__(self):
                self.reset_calls = 0

            def reset(self):
                self.reset_calls += 1

            def summary(self):
                return {"transformer_total_seconds": 0.25}

        dataset = FakeDataset()
        profiler = FakeProfiler()
        with tempfile.TemporaryDirectory() as directory:
            text_path = Path(directory) / "texts.pkl"
            torch.save(["first", "second"], text_path)
            result = offline.time_global_offline_encode(
                [("toy", dataset, text_path)],
                torch.device("cpu"),
                transformer_profiler=profiler,
            )

        self.assertEqual(dataset.received, [["first", "second"]])
        self.assertEqual(profiler.reset_calls, 1)
        self.assertIn("encode_seconds", result)
        self.assertEqual(
            result["transformer_profile"]["transformer_total_seconds"],
            0.25,
        )

    def test_cuda_events_can_be_flushed_per_micro_batch(self):
        offline = load_offline_timing_module()
        offline.utils = SimpleNamespace(synchronize=torch.cuda.synchronize)
        timer = offline.OfflineEncodeTimer()
        model = ToyBertModel(layers=1).to(self.device).eval()
        profiler = AggregateTransformerProfiler(model, device=self.device).start()
        with torch.inference_mode():
            output = model(torch.randint(0, 32, (1, 3), device=self.device))
            cpu_output = timer.copy_to_cpu(output)
        torch.testing.assert_close(cpu_output, output.cpu())
        self.assertEqual(timer.embedding_d2h_batches, 1)
        self.assertGreater(timer.embedding_d2h_seconds, 0.0)
        profiler.flush_completed()
        self.assertEqual(profiler._pending_cuda_events, [])
        report = profiler.summary()
        profiler.close()
        self.assertEqual(report["backend"], "cuda_event")
        self.assertTrue(report["coverage_complete"])


if __name__ == "__main__":
    unittest.main()
