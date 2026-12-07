"""Build exact full-graph and task-topology degree distributions, offline.

All writes, including optional library caches, are confined to this directory.
Input datasets/checkpoints are read-only; no dataset constructor is invoked.
Run with the existing OFA Python environment and -B. --render-only embeds an
existing data.json into dashboard.html without reloading datasets.
"""
import argparse
import csv
from datetime import datetime
import hashlib
import json
import os
from pathlib import Path
from zoneinfo import ZoneInfo

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
for key, suffix in {
    "XDG_CACHE_HOME": "_cache", "MPLCONFIGDIR": "_cache/matplotlib",
    "TORCH_HOME": "_cache/torch", "TRITON_CACHE_DIR": "_cache/triton",
}.items():
    os.environ[key] = str(HERE / suffix)
os.environ["PYTHONDONTWRITEBYTECODE"] = "1"

TASKS = ["cora_node", "cora_link", "pubmed_node", "pubmed_link", "arxiv", "wn18rr"]
LABELS = dict(cora_node="Cora_node", cora_link="Cora_link", pubmed_node="Pubmed_node",
              pubmed_link="Pubmed_link", arxiv="Arxiv", wn18rr="WN18RR")
METRICS = [
    dict(id="neighbors", label="独立邻居数", description="忽略方向，合并重复连接，排除自环；每个不同邻居计一次。"),
    dict(id="endpoint", label="HEAT 端点计数", description="沿用项目边记录，源端与目标端各计一次；保留多关系、反向和重复记录，自环计两次。"),
]


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def array_hash(array):
    return hashlib.sha256(array.tobytes()).hexdigest()


def tensor_hash(tensor):
    tensor = tensor.detach().cpu().contiguous()
    digest = hashlib.sha256()
    digest.update(str(tensor.dtype).encode())
    digest.update(str(tuple(tensor.shape)).encode())
    digest.update(tensor.numpy().tobytes())
    return digest.hexdigest()


def write_csv(path, fields, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def render():
    template = HERE / "dashboard.html"
    if not template.exists():
        print("Data and CSV files ready; dashboard.html not present yet.", flush=True)
        return
    html = template.read_text(encoding="utf-8")
    token = "__DEGREE_DATA_JSON__"
    assert html.count(token) == 1, "Template must contain exactly one data placeholder"
    data = json.loads((HERE / "data.json").read_text(encoding="utf-8"))
    embedded = json.dumps(data, ensure_ascii=False, separators=(",", ":")).replace("<", "\\u003c")
    (HERE / "index.html").write_text(html.replace(token, embedded), encoding="utf-8")
    print("Rendered", HERE / "index.html", flush=True)


def build():
    import numpy as np
    import torch
    from torch_geometric.utils import to_networkx

    torch.set_num_threads(2)
    source_records, checks, graphs, summary_rows = [], [], [], []
    seen_sources = set()

    def source(path, role):
        path = Path(path)
        if path not in seen_sources:
            source_records.append(dict(path=str(path.relative_to(ROOT)), role=role,
                                       bytes=path.stat().st_size, sha256=sha256(path)))
            seen_sources.add(path)
        return path

    def load(path, role):
        return torch.load(source(path, role), map_location="cpu", weights_only=False)

    manifests = {}
    saved_vertices = {}
    for task in TASKS:
        path = ROOT / "run/mix_precision_exp/lab1/select_quant/runs" / (
            "cora_node_rank_20261113/manifest.json" if task == "cora_node"
            else f"five_tasks_20261113/{task}/manifest.json")
        manifests[task] = json.loads(source(path, "existing experiment manifest").read_text())["inputs"]
        info = manifests[task]["vertices"]
        saved_vertices[task] = load(info["path"], "saved task params/splits/degrees for cross-check only")
        assert sha256(info["path"]) == info["sha256"], task

    dataset_edges, dataset_nodes, external_ids = {}, {}, {}
    for name in ("cora", "pubmed"):
        dirname = "Cora" if name == "cora" else "Pubmed"
        raw = load(ROOT / f"data/single_graph/{dirname}/{name}.pt", "raw source graph")
        n = int(raw.num_nodes)
        # Exactly the conversion in data/single_graph/{Cora,Pubmed}/gen_data.py.
        graph = to_networkx(raw, to_undirected=True)
        edges = torch.tensor(list(graph.edges()), dtype=torch.long).T.contiguous()
        assert tensor_hash(edges) == manifests[name + "_node"]["graph_edges_sha256"]
        dataset_edges[name], dataset_nodes[name] = edges, n
        external_ids[name] = None
        checks.append(dict(check="raw_to_project_topology_hash", graph=name, passed=True))
        del raw, graph

    raw = load(ROOT / "cache_data/arxiv/raw/ogbn_arxiv/processed/geometric_data_processed.pt",
               "existing OGB processed original graph, no OGB constructor")
    arxiv = raw[0]
    dataset_edges["arxiv"] = arxiv.edge_index.detach().cpu().long().contiguous()
    dataset_nodes["arxiv"] = int(arxiv.num_nodes)
    external_ids["arxiv"] = None
    assert tensor_hash(dataset_edges["arxiv"]) == manifests["arxiv"]["graph_edges_sha256"]
    checks.append(dict(check="raw_to_project_topology_hash", graph="arxiv", passed=True))
    del raw, arxiv

    kg_root = ROOT / "data/KG/WN18RR"
    entity_path = source(kg_root / "entity2text.txt", "WN18RR node-ID order")
    entities = [line.strip().split("\t")[0] for line in entity_path.read_text().splitlines()]
    assert len(entities) == len(set(entities))
    entity_to_id = {name: i for i, name in enumerate(entities)}
    kg_parts = {}
    unknown_entities = []
    for split in ("train", "valid", "test"):
        path = source(kg_root / f"{split}.txt", f"WN18RR {split} triples")
        text = path.read_text()
        assert text.endswith("\n"), "Source loader expects trailing newline"
        edges = []
        for line in text.splitlines():
            head, relation, tail = line.split()
            for name in (head, tail):
                if name not in entity_to_id:
                    entity_to_id[name] = len(entities)
                    entities.append(name)
                    unknown_entities.append(name)
            edges.append((entity_to_id[head], entity_to_id[tail]))
        kg_parts[split] = torch.tensor(edges, dtype=torch.long).T.contiguous()
    dataset_edges["wn18rr"] = torch.cat([kg_parts[s] for s in ("train", "valid", "test")], dim=1)
    dataset_nodes["wn18rr"] = len(entities)
    external_ids["wn18rr"] = entities
    assert tensor_hash(kg_parts["train"]) == manifests["wn18rr"]["sampling_topology_sha256"]
    assert dataset_nodes == dict(cora=2708, pubmed=19717, arxiv=169343, wn18rr=40943)
    checks.append(dict(check="WN18RR ID order and train topology hash", passed=True,
                       extra_entities_after_entity2text=unknown_entities))

    # Reproduce only the positive-edge partition from current TaskData's
    # fixed_link_split; negative examples do not form topology edges.
    def train_edges(name):
        edge_index, n = dataset_edges[name], dataset_nodes[name]
        task = name + "_link"
        seed = int(manifests[task]["architecture_sampling"]["seed"])
        lo, hi = edge_index.min(0).values, edge_index.max(0).values
        keys, inverse = torch.unique(lo * n + hi, return_inverse=True)
        permutation = torch.randperm(len(keys), generator=torch.Generator().manual_seed(seed))
        boundaries = (int(len(keys) * .85), int(len(keys) * .90))
        groups = torch.empty(len(keys), dtype=torch.long)
        groups[permutation[:boundaries[0]]] = 0
        groups[permutation[boundaries[0]:boundaries[1]]] = 1
        groups[permutation[boundaries[1]:]] = 2
        for idx, split in enumerate(("train", "valid", "test")):
            ids = (groups[inverse] == idx).nonzero().flatten()
            assert tensor_hash(ids) == manifests[task]["splits"][split], (task, split)
            assert torch.equal(ids, saved_vertices[task]["split"][split]), (task, split)
        ids = (groups[inverse] == 0).nonzero().flatten()
        topology = edge_index[:, ids]
        assert tensor_hash(topology) == manifests[task]["sampling_topology_sha256"]
        checks.append(dict(check="current fixed_link_split seed and saved split/topology", graph=task,
                           seed=seed, passed=True))
        return topology

    task_edges = dict(cora_node=dataset_edges["cora"], cora_link=train_edges("cora"),
                      pubmed_node=dataset_edges["pubmed"], pubmed_link=train_edges("pubmed"),
                      arxiv=dataset_edges["arxiv"], wn18rr=kg_parts["train"])

    def stats(degree):
        hist = np.bincount(degree, minlength=int(degree.max()) + 1)
        assert int(hist.sum()) == len(degree)
        assert int(np.dot(np.arange(len(hist), dtype=np.int64), hist)) == int(degree.sum())
        result = dict(max_degree=int(degree.max()), min_degree=int(degree.min()),
                      mean_degree=float(degree.mean()), median_degree=float(np.median(degree)),
                      isolated_nodes=int(hist[0]), le25_count=int((degree <= 25).sum()),
                      le25_percent=100 * int((degree <= 25).sum()) / len(degree),
                      degree_sum=int(degree.sum()),
                      histogram=[[i, int(count)] for i, count in enumerate(hist)])
        return result

    def add_graph(identifier, scope, name, dataset, labels, edges, description):
        n = dataset_nodes[dataset]
        raw = edges.numpy()
        assert raw.shape[0] == 2 and raw.min() >= 0 and raw.max() < n
        endpoint = np.bincount(raw.reshape(-1), minlength=n).astype(np.int64)
        lo, hi = raw.min(axis=0), raw.max(axis=0)
        nonself = lo != hi
        simple_keys = np.unique(lo[nonself] * n + hi[nonself])
        ends = np.concatenate((simple_keys // n, simple_keys % n))
        neighbors = np.bincount(ends, minlength=n).astype(np.int64)
        assert int(endpoint.sum()) == 2 * raw.shape[1]
        assert int(neighbors.sum()) == 2 * len(simple_keys)
        assert np.all(neighbors <= endpoint)
        metric_results = {"neighbors": stats(neighbors), "endpoint": stats(endpoint)}
        graph = dict(id=identifier, scope=scope, name=name, task_labels=labels,
                     node_count=n, edge_record_count=int(raw.shape[1]),
                     simple_undirected_edge_count=len(simple_keys),
                     self_loop_records=int((~nonself).sum()),
                     description=description, metrics=metric_results,
                     vertex_csv=f"csv/{identifier}_vertices.csv",
                     distribution_csv={metric: f"csv/{identifier}_{metric}_distribution.csv" for metric in metric_results})
        graphs.append(graph)
        fields = ["graph_id", "node_id", "external_entity_id", "neighbors_degree", "endpoint_degree"]
        entity_names = external_ids[dataset]
        write_csv(HERE / graph["vertex_csv"], fields, (
            dict(graph_id=identifier, node_id=i, external_entity_id=entity_names[i] if entity_names else "",
                 neighbors_degree=int(neighbors[i]), endpoint_degree=int(endpoint[i])) for i in range(n)))
        for metric, values in metric_results.items():
            cumulative = 0
            distribution = []
            for degree, count in values["histogram"]:
                cumulative += count
                distribution.append(dict(graph_id=identifier, scope=scope, graph_name=name,
                                         metric=metric, degree=degree, vertex_count=count,
                                         percentage=100 * count / n, cumulative_count=cumulative,
                                         cumulative_percentage=100 * cumulative / n))
            write_csv(HERE / graph["distribution_csv"][metric], list(distribution[0]), distribution)
            summary_rows.append(dict(graph_id=identifier, scope=scope, graph_name=name,
                                     tasks=";".join(labels), node_count=n, edge_record_count=int(raw.shape[1]),
                                     simple_undirected_edge_count=len(simple_keys), metric=metric,
                                     **{k: v for k, v in values.items() if k != "histogram"}))
        checks.append(dict(check="degree histogram counts/weighted sum and both handshake identities",
                           graph=identifier, passed=True, neighbors_sha256=array_hash(neighbors),
                           endpoint_sha256=array_hash(endpoint)))
        print(json.dumps(dict(graph=identifier, nodes=n, edges=graph["edge_record_count"],
                              simple_edges=len(simple_keys), neighbors_max=int(neighbors.max()),
                              endpoint_max=int(endpoint.max())), ensure_ascii=False), flush=True)
        return endpoint

    dataset_labels = dict(cora=["Cora_node", "Cora_link"], pubmed=["Pubmed_node", "Pubmed_link"],
                          arxiv=["Arxiv"], wn18rr=["WN18RR"])
    names = dict(cora="Cora", pubmed="Pubmed", arxiv="Arxiv", wn18rr="WN18RR")
    full_endpoints = {}
    for dataset, edges in dataset_edges.items():
        description = ("全图：训练、验证、测试三部分的全部已知三元组，仅用于分布统计。"
                       if dataset == "wn18rr" else "完整原图，包含所有原始节点和原图连接。")
        full_endpoints[dataset] = add_graph("dataset_" + dataset, "datasets", names[dataset], dataset,
                                           dataset_labels[dataset], edges, description)
    for task, edges in task_edges.items():
        dataset = task.split("_")[0]
        description = ("训练底图：仅保留训练边；节点全集保留，含孤立节点。"
                       if task.endswith("_link") else "训练底图：仅训练三元组；节点全集保留，含孤立节点。"
                       if task == "wn18rr" else "节点任务使用完整原图拓扑，不使用测试标签。")
        endpoint = add_graph("task_" + task, "tasks", LABELS[task], dataset, [LABELS[task]], edges, description)
        saved_degree = saved_vertices[task]["degree"].detach().cpu().numpy()
        assert np.array_equal(endpoint, saved_degree), (task, "saved degree differs from current topology")
        assert tensor_hash(torch.from_numpy(endpoint)) == manifests[task]["degree_sha256"]
        history_path = ROOT / f"outputs/degree_top10_20261111/{task}_global.pt"
        historical = load(history_path, "independent historical full-graph degree cross-check")
        assert np.array_equal(full_endpoints[dataset], historical["global_degree"].numpy()), task
        checks.append(dict(check="current topology equals task degree and historical full-degree cross-check",
                           graph=task, passed=True))

    write_csv(HERE / "summary.csv", list(summary_rows[0]), summary_rows)
    vertex_fields = ["scope", "graph_id", "graph_name", "node_id", "external_entity_id",
                     "neighbors_degree", "endpoint_degree"]
    with (HERE / "vertex_degrees.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=vertex_fields)
        writer.writeheader()
        for graph in graphs:
            with (HERE / graph["vertex_csv"]).open(encoding="utf-8", newline="") as source_file:
                for row in csv.DictReader(source_file):
                    writer.writerow(dict(scope=graph["scope"], graph_name=graph["name"], **row))
    combined = []
    for graph in graphs:
        for metric, values in graph["metrics"].items():
            cumulative = 0
            for degree, count in values["histogram"]:
                cumulative += count
                combined.append(dict(graph_id=graph["id"], scope=graph["scope"], graph_name=graph["name"],
                                     metric=metric, degree=degree, vertex_count=count,
                                     percentage=100 * count / graph["node_count"], cumulative_count=cumulative,
                                     cumulative_percentage=100 * cumulative / graph["node_count"]))
    write_csv(HERE / "degree_distribution.csv", list(combined[0]), combined)
    timestamp = datetime.now(ZoneInfo("Asia/Shanghai")).isoformat(timespec="seconds")
    data = dict(schema_version=1, generated_at=timestamp, default_scope="datasets", default_metric="neighbors",
                metrics=METRICS, scopes=[dict(id="datasets", label="四个数据集 · 完整原图"),
                                         dict(id="tasks", label="六个任务 · 实际底图")], graphs=graphs)
    (HERE / "data.json").write_text(json.dumps(data, ensure_ascii=False, separators=(",", ":")) + "\n", encoding="utf-8")
    for path in (Path(__file__), ROOT / "run/qat/tasks.py", ROOT / "data/single_graph/Cora/gen_data.py",
                 ROOT / "data/single_graph/Pubmed/gen_data.py", ROOT / "data/KG/gen_data.py"):
        source(path, "relevant code provenance")
    provenance = dict(schema_version=1, generated_at=timestamp,
                      definitions={entry["id"]: entry["description"] for entry in METRICS},
                      scopes={"datasets": "four complete original datasets; WN includes train+valid+test for statistics only",
                              "tasks": "six actual message-passing base topologies: node tasks full, link tasks train, WN train"},
                      exclusions="NOI/ClassNode/prompt edges; sampled subgraph repeats; negative query pairs",
                      cora_pubmed_conversion="exact source to_networkx(to_undirected=True) + list(graph.edges()), each undirected edge once",
                      link_split="current fixed_link_split positive-edge partition by undirected pair, seed=1, 85/5/10",
                      wn_entity_mapping="entity2text order, then unseen endpoints appended train/valid/test in file order",
                      node_id_mapping="Cora/Pubmed/Arxiv original tensor row; WN IDs exported as external_entity_id in per-node CSV",
                      sources=source_records, checks=checks,
                      versions=dict(python=os.sys.version, torch=torch.__version__, numpy=np.__version__),
                      summary_rows=len(summary_rows), distribution_rows=len(combined))
    (HERE / "provenance.json").write_text(json.dumps(provenance, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print("Validated", len(graphs), "graphs and", len(summary_rows), "distributions.", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--render-only", action="store_true")
    args = parser.parse_args()
    if not args.render_only:
        build()
    render()
