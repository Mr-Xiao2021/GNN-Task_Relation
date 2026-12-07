"""Validate current balanced PTQ caches and reuse the retained fixed test graphs.

This reader keeps its own input contract instead of importing the mutable
select_quant experiment runner. It never encodes texts or evaluates a model.
"""
from __future__ import annotations

import hashlib
import importlib.util
import json
import os
from pathlib import Path
import sys


PRECISIONS = ("a8w8", "a8w4", "a4w4")
TASKS = ("cora_node", "cora_link", "pubmed_node", "pubmed_link", "arxiv", "wn18rr")


def _require(value, message):
    if not value:
        raise ValueError(message)


def _json(path):
    return json.loads(Path(path).read_text())


def _sha256(path):
    value = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            value.update(block)
    return value.hexdigest()


def _module(name, path):
    path = Path(path).resolve()
    if name in sys.modules:
        result = sys.modules[name]
        _require(Path(result.__file__).resolve() == path, "Unexpected imported module: " + name)
        return result
    spec = importlib.util.spec_from_file_location(name, path)
    result = importlib.util.module_from_spec(spec)
    sys.modules[name] = result
    spec.loader.exec_module(result)
    return result


def _load_caches(root, task, params, config, helpers):
    import torch

    mix = root / "run/mix_precision_exp"
    encoder = helpers["encode"]
    validator = _module("heat_balanced_cache_validator", mix / "node-llm-quant/run/worker.py")
    latest_path = mix / "node-llm-quant/latest.json"
    refresh = _json(latest_path)
    status_path = Path(refresh["status"])
    published = _json(status_path)
    _require(published["stage"] == "completed" and published["precisions"] == list(PRECISIONS)
             and published["completed_cache_count"] == 18,
             "Balanced cache refresh is incomplete")
    records = {(r["task"], r["precision"]): r for r in published["published"]}
    _require(len(records) == 18, "Published cache records are missing or duplicated")
    dataset = task.task.split("_", 1)[0]
    fp32_path = mix / "fp32" / dataset / (task.task + ".pt")
    fp32_hash = _sha256(fp32_path)
    _require(fp32_hash == config["original"]["features"]["fp32"]["sha256"],
             "Historical FP32 source changed")
    fp32 = torch.load(fp32_path, map_location="cpu", weights_only=False)
    identity, fingerprint = fp32["metadata"]["identity"], fp32["metadata"]["identity_sha256"]
    _require(encoder._json_hash(identity) == fingerprint, "Corrupt FP32 identity")
    expected = {
        "task": task.task, "fields": list(task.fields),
        "group_sizes": [len(g) for g in task.texts],
        "text_sha256": encoder._json_hash([[str(t) for t in g] for g in task.texts]),
        "embedding_dim": int(params.emb_dim), "max_length": int(params.llm_max_length),
        "encode_batch_size": int(params.llm_b_size),
    }
    _require(all(identity.get(k) == v for k, v in expected.items()), "FP32 task/text identity mismatch")
    _require(fp32["task"] == task.task and fp32["fields"] == list(task.fields)
             and fp32["node_ids"].dtype == torch.long
             and torch.equal(fp32["node_ids"], torch.arange(int(task.graph.num_nodes))),
             "FP32 task, fields or node ordering changed")
    _require(len(fp32["features"]) == len(task.fields), "FP32 text groups are incomplete")
    for field, values, texts in zip(task.fields, fp32["features"], task.texts):
        _require(torch.is_tensor(values) and values.dtype == torch.float32
                 and values.device.type == "cpu"
                 and tuple(values.shape) == (len(texts), int(params.emb_dim))
                 and bool(torch.isfinite(values).all()), "Invalid FP32 feature group: " + field)
    caches = {"fp32": fp32}
    files = {"fp32": {"path": str(fp32_path), "sha256": fp32_hash,
                       "identity_sha256": fingerprint, "bytes": fp32_path.stat().st_size}}
    shared_identity = None
    for precision in PRECISIONS:
        record = records[task.task, precision]
        path = mix / precision / dataset / (task.task + ".pt")
        state_path = path.with_name(task.task + "_quant_state.pt")
        _require(path.resolve() == Path(record["path"]).resolve()
                 and state_path.resolve() == Path(record["state_path"]).resolve(),
                 "Published cache paths differ: " + precision)
        _require(_sha256(path) == record["cache_sha256"]
                 and _sha256(state_path) == record["state_sha256"],
                 "Published balanced feature/state bytes changed: " + precision)
        payload = torch.load(path, map_location="cpu", weights_only=False)
        state = torch.load(state_path, map_location="cpu", weights_only=False)
        metadata = payload["metadata"]
        validator.validate_cache(payload, state, fp32, precision, task.task,
                                 metadata["identity_sha256"], record["state_sha256"])
        spec = metadata["identity"]["balanced_ptq_refresh"]
        _require(spec["fp32_identity_sha256"] == fingerprint and spec["fp32_file_sha256"] == fp32_hash,
                 "Balanced cache refers to another FP32 encoder")
        _require(spec["node_precision_scope"] == "all_original_nodes" and spec["balance_alpha"] == 0.5
                 and spec["method"] == "balanced_token_dynamic", "Unexpected quantization method")
        _require(validator.matches_calibration_source(spec["implementation_sha256"]["quantization"]),
                 "Unexpected calibration source for published cache")
        if shared_identity is None:
            shared_identity = metadata["identity_sha256"]
        _require(metadata["identity_sha256"] == shared_identity, "Precision caches have different source identities")
        caches[precision] = payload
        files[precision] = {
            "path": str(path), "sha256": record["cache_sha256"], "bytes": path.stat().st_size,
            "identity_sha256": metadata["identity_sha256"], "quant_state_sha256": record["state_sha256"],
            "effective_state_sha256": metadata["effective_state_sha256"], "method": metadata["variant"],
            "node_precision_scope": metadata["node_precision_scope"],
        }
    refresh_metadata = {"latest": str(latest_path), "latest_sha256": _sha256(latest_path),
                        "status": str(status_path), "status_sha256": _sha256(status_path)}
    return caches, files, refresh_metadata


def _load_graphs(ev, directory, config, params):
    sampling = config["sampling"]
    if sampling["format"] == "monolithic":
        path = directory / sampling["file"]
        _require(path.resolve().parent == (directory / "graphs").resolve(), "Invalid fixed sampling path")
        _require(_sha256(path) == sampling["sha256"] == config["sampling_sha256"],
                 "Fixed test graph bytes changed")
        payload = ev._load(path)
        _require(payload["input_fingerprint"] == sampling["input_fingerprint"], "Fixed graph identity changed")
        _require(payload["seeds"] == [int(params.seed) + 10000], "Fixed sampling seed changed")
        _require(len(payload["graphs"]) == 1, "Expected one fixed test repeat")
        graphs = payload["graphs"][0]
    else:
        _require(sampling["format"] == "sharded", "Unknown fixed graph storage format")
        graph_dir = directory / sampling["directory"]
        _require(graph_dir.resolve() == (directory / "graphs").resolve(), "Invalid fixed graph directory")
        records = sampling["shards"]
        _require(len({r["file"] for r in records}) == len(records), "Duplicate fixed graph shards")
        for record in records:
            path = graph_dir / record["file"]
            _require(path.resolve().parent == graph_dir.resolve() and int(record["count"]) > 0
                     and _sha256(path) == record["sha256"], "Fixed test graph shard changed")
        graphs = ev.GraphShards(graph_dir, records)
    _require(len(graphs) == config["query_count"], "Fixed graphs do not cover every test query")
    return graphs


def load_inputs(task_name, root, device, threads, progress_callback=None):
    """Return params/task/source/ev for one task, without any model inference."""
    import torch

    _require(task_name in TASKS and int(threads) > 0, "Invalid task or CPU thread count")
    root = Path(root).resolve()
    heat = root / "run/mix_precision_exp/lab1/heat_quant"
    select = root / "run/mix_precision_exp/lab1/select_quant"
    for key, value in {"HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1", "WANDB_MODE": "disabled",
                       "TOKENIZERS_PARALLELISM": "false", "CUBLAS_WORKSPACE_CONFIG": ":4096:8"}.items():
        os.environ.setdefault(key, value)
    os.chdir(root)
    sys.path.insert(0, str(root))
    helper_dir = select / "code/multitask"
    sys.path.insert(0, str(helper_dir))
    helpers = {name: _module(name, helper_dir / (name + ".py"))
               for name in ("encode", "evaluate", "run_task")}
    ev = helpers["evaluate"]
    from run.mix_precision_exp.lab1.heat_quant.code import tasks
    from gp.utils.utils import set_random_seed
    from run.eval.eval_utils import parse_eval_params

    def progress(stage):
        if progress_callback is not None:
            progress_callback({"stage": stage, "task": task_name})

    torch.set_num_threads(int(threads))
    torch.set_float32_matmul_precision("highest")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    directory = select / "inputs" / task_name
    config_path = directory / "config.json"
    config = _json(config_path)
    _require(config["task"] == task_name, "Wrong fixed input task")
    retained_path = heat / "provenance/fp32_baselines.json"
    retained = _json(retained_path)
    baseline = retained["backends"]["rgcn"][task_name]
    _require(_sha256(config_path) == baseline["migrated_input_config"]["sha256"],
             "Fixed input configuration changed since retained FP32 evaluation")
    original_source = baseline["source"]
    _require(config["sampling_sha256"] == original_source["sampling_sha256"]
             and int(config["query_count"]) == int(original_source["test_queries_per_repeat"])
             and int(original_source["repeats"]) == 1, "Retained FP32 fixed inputs differ")
    launch, original = config["launch"], config["original"]
    _require(int(launch["repeats"]) == 1, "Expected exactly one retained fixed test repeat")
    params = parse_eval_params(task_name, launch["checkpoint"], [
        "--checkpoint", launch["checkpoint"], "--vertices", launch["vertices"], "--device", str(device),
        "--batch_size", str(launch["eval_batch_size"]), "--llm_b_size", str(launch["encode_batch_size"]),
        "--num_workers", "0", "--test_rep", "1"], task_specs=tasks.TASKS)
    params.sampling_shard_size = launch.get("sampling_shard_size", 1024)
    set_random_seed(params.seed)
    progress("restoring_original_graph")
    task = helpers["run_task"].restore_task(params, root, task_type=tasks.TaskData)
    progress("validating_current_caches")
    caches, files, refresh = _load_caches(root, task, params, config, helpers)
    current = ev._input_manifest(params, task, files, "rank", 1, task_source=tasks.__file__)
    for key in ("architecture_sampling", "splits", "negative_edges", "knowledge_graph_queries",
                "split_protocol", "offline_text_source", "graph_edges_sha256", "graph_labels_sha256",
                "sampling_topology_sha256", "degree_sha256"):
        if key in original:
            _require(current[key] == original[key], "Original graph/query settings changed: " + key)
    for key in ("checkpoint", "vertices"):
        _require(current[key]["sha256"] == original[key]["sha256"], "Original " + key + " changed")
    ev.check_fixed_dependencies(original, current, root, tasks.__file__)
    node_to_bin, groups = ev.degree_bins(task.degree, "rank")
    _require(ev._tensor_sha256(node_to_bin) == config["node_to_bin_sha256"], "Degree-group membership changed")
    statistics = config["statistics"]
    _require(len(statistics) == 10 and all(int(v) >= 0 for group in statistics for v in group.values()),
             "Missing or invalid degree-group exposure statistics")
    progress("loading_fixed_test_graphs")
    graphs = _load_graphs(ev, directory, config, params)
    datasets = ev.build_id_datasets(params, task, caches["fp32"]["features"])
    _require(len(datasets["test"]) == config["query_count"], "Test query count differs")
    metadata = {
        "task": task_name, "input_config": str(config_path), "input_config_sha256": _sha256(config_path),
        "sampling_sha256": config["sampling_sha256"], "node_to_bin_sha256": config["node_to_bin_sha256"],
        "query_count": len(datasets["test"]), "architecture_sampling": current["architecture_sampling"],
        "features": files, "refresh": refresh, "method": "balanced_token_dynamic", "precisions": list(PRECISIONS),
        "auxiliary_precision": "fp32", "gnn_precision": "fp32", "transformer_instantiated": False,
        "fixed_test_graphs_reused": True, "code_sha256": _sha256(__file__),
        "shared_dependencies": current["dependency_sha256"], "shared_evaluator_sha256": current["source_sha256"],
    }
    source_metadata = {
        key: original_source[key] for key in ("strategy", "task", "run_fingerprint", "input_fingerprint",
                                              "sampling_sha256", "repeats", "test_queries_per_repeat")
    }
    source_metadata.update(
        source_dir=str(directory), input_config_sha256=metadata["input_config_sha256"],
        retained_baselines={"path": str(retained_path), "sha256": _sha256(retained_path)},
        validation="current feature/state bytes, original FP32 source, checkpoint/vertices, graph, labels, splits, degree grouping and all fixed graph files verified",
    )
    source = {
        "caches": caches, "files": files, "graph_repeats": [graphs],
        "node_to_bin": node_to_bin, "groups": groups, "statistics": [statistics],
        "baselines": baseline["repeats"], "source_metadata": source_metadata,
        "metadata": metadata,
    }
    progress("inputs_validated")
    return {"params": params, "task": task, "source": source, "ev": ev}
