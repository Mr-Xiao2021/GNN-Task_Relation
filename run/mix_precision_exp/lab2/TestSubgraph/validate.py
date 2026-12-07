"""Independently replay and validate every exported test-item subgraph.

Only reads this directory's input snapshots and outputs. It deliberately does
not import the sampling/export implementation or any project modules.
"""

import argparse
import csv
import hashlib
import json
import os
import re
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
from scipy.sparse import csr_array


HERE = Path(__file__).resolve().parent
TASKS = ("cora_node", "cora_link", "pubmed_node", "pubmed_link", "arxiv", "wn18rr")
PAIR_TASKS = {"cora_link", "pubmed_link", "wn18rr"}
CLASSES = dict(cora_node=7, cora_link=2, pubmed_node=3, pubmed_link=2, arxiv=40, wn18rr=11)
TEST_COUNTS = dict(cora_node=2068, cora_link=1056, pubmed_node=19157,
                   pubmed_link=8866, arxiv=48603, wn18rr=3134)
ITEM_FIELDS = {
    "task", "item_index", "root_0", "root_1", "label", "source_item_id",
    "real_nodes", "auxiliary_nodes", "total_nodes", "unique_real_nodes",
}
SUMMARY_COLUMNS = {
    "node": ["root_0", "total_nodes"],
    "pair": ["root_0", "root_1", "total_nodes"],
}
INTEGER = re.compile(r"-?(?:0|[1-9][0-9]*)\Z")
ID_LINE = re.compile(r"(?:0|[1-9][0-9]*)(?: (?:0|[1-9][0-9]*))*\n\Z")


def require(condition, message):
    if not condition:
        raise ValueError(message)


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def checked_file(record):
    relative = Path(record["path"])
    path = (HERE / relative).resolve()
    require(not relative.is_absolute() and path.is_relative_to(HERE),
            f"File must be inside TestSubgraph: {relative}")
    require(path.is_file(), f"Missing file: {relative}")
    require(sha256(path) == record["sha256"], f"SHA256 mismatch: {relative}")
    return path


def integer(value, context):
    require(isinstance(value, str) and INTEGER.fullmatch(value) is not None,
            f"Expected an integer at {context}: {value!r}")
    return int(value)


def read_items(record):
    path = checked_file(record)
    items = {task: {} for task in TASKS}
    with path.open(encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        fields = reader.fieldnames or []
        require(set(fields) == ITEM_FIELDS and len(fields) == len(ITEM_FIELDS),
                "items.csv has unexpected or repeated columns")
        for line_number, row in enumerate(reader, 2):
            context = f"items.csv:{line_number}"
            require(set(row) == ITEM_FIELDS, f"Malformed CSV row at {context}")
            task = row["task"]
            require(task in items, f"Unknown task at {context}: {task}")
            parsed = {}
            for key in ITEM_FIELDS - {"task"}:
                if key == "root_1" and row[key] == "":
                    parsed[key] = None
                else:
                    parsed[key] = integer(row[key], f"{context}/{key}")
            index = parsed["item_index"]
            require(index >= 0 and index not in items[task],
                    f"Negative or duplicate item index at {context}")
            items[task][index] = parsed
    return items


def read_id_line(handle, context):
    line = handle.readline()
    require(ID_LINE.fullmatch(line) is not None,
            f"Expected nonnegative integer IDs with single spaces and newline: {context}")
    return [int(token) for token in line[:-1].split(" ")]


def load_snapshot(path):
    with np.load(path, allow_pickle=False) as stored:
        required = {"num_nodes", "edge_index", "test_roots", "test_labels", "source_item_ids", "num_classes"}
        require(required.issubset(stored.files), f"Missing input fields: {path.name}")
        values = {key: stored[key] for key in required}
    for key, array in values.items():
        require(np.issubdtype(array.dtype, np.integer), f"Noninteger input array: {path.name}/{key}")
    for key in ("num_nodes", "num_classes"):
        require(values[key].shape == (), f"Expected scalar: {path.name}/{key}")
    n = int(values["num_nodes"])
    require(n > 0, f"Invalid node count: {path.name}")
    edges = values["edge_index"]
    roots = values["test_roots"]
    require(edges.ndim == 2 and edges.shape[0] == 2, f"Invalid edge shape: {path.name}")
    require(roots.ndim == 2 and len(roots) > 0, f"Invalid roots shape: {path.name}")
    for key in ("test_labels", "source_item_ids"):
        require(values[key].shape == (len(roots),), f"Invalid item array shape: {path.name}/{key}")
    for key in ("edge_index", "test_roots"):
        array = values[key]
        require(bool(np.all((array >= 0) & (array < n))), f"Out-of-range vertex ID: {path.name}/{key}")
    return values


def independent_neighbors(edges, n):
    """Build an undirected adjacency table; only its integer row indices matter."""
    starts = np.concatenate((edges[0], edges[1]))
    ends = np.concatenate((edges[1], edges[0]))
    matrix = csr_array((np.ones(len(starts), dtype=np.int64), (starts, ends)), shape=(n, n))
    matrix.sum_duplicates()
    matrix.sort_indices()
    return matrix.indptr, matrix.indices


def replay(roots, indptr, indices, rng, hop, limit):
    """Use Python sets and row offsets, independently of the exporter's sampler."""
    frontier = [int(node) for node in roots]
    visited = set(frontier)
    result = list(frontier)
    for _ in range(hop):
        candidates = set()
        for node in frontier:
            candidates.update(indices[indptr[node]:indptr[node + 1]])
        candidates.difference_update(visited)
        # Even candidates omitted by the cap become visited in OFA sampling.
        visited.update(candidates)
        if not candidates:
            break
        ordered = sorted(candidates)
        if len(ordered) > limit:
            frontier = rng.choice(ordered, size=limit, replace=True).tolist()
        else:
            frontier = ordered
        result.extend(int(node) for node in frontier)
    return result


def validate_task(task, record, item_rows, sampling):
    source = checked_file(record["input"])
    subgraph_path = checked_file(record["outputs"]["subgraph"])
    summary_path = checked_file(record["outputs"]["summary"])
    require(source.relative_to(HERE).as_posix() == f"inputs/{task}.npz", f"Wrong input filename: {task}")
    require(subgraph_path.name == f"{task}_subgraph.txt", f"Wrong subgraph filename: {task}")
    require(summary_path.name == f"{task}_subgraph_summary.txt", f"Wrong summary filename: {task}")
    snapshot = load_snapshot(source)
    n = int(snapshot["num_nodes"])
    roots = snapshot["test_roots"]
    classes = int(snapshot["num_classes"])
    auxiliary = classes + 1
    count = len(roots)
    require(count == TEST_COUNTS[task], f"Unexpected full-test item count: {task}")
    root_count = 2 if task in PAIR_TASKS else 1
    require(roots.shape[1] == root_count, f"Wrong number of roots: {task}")
    require(classes == CLASSES[task], f"Unexpected class count: {task}")
    for key, expected in (("num_test_items", count), ("num_nodes", n),
                          ("num_classes", classes), ("auxiliary_nodes", auxiliary)):
        require(type(record[key]) is int and record[key] == expected,
                f"Manifest/input mismatch: {task}/{key}")
    require(set(item_rows) == set(range(count)), f"Incomplete item indices in items.csv: {task}")
    indptr, indices = independent_neighbors(snapshot["edge_index"], n)
    rng = np.random.RandomState(sampling["seed"])
    total_real = total_unique = duplicate_items = 0
    minimum, maximum = None, 0
    started = time.monotonic()
    with subgraph_path.open(encoding="ascii", newline="") as nodes_file, \
            summary_path.open(encoding="ascii", newline="") as summary_file:
        for index, target in enumerate(roots):
            context = f"{task}, item {index} (line {index + 1})"
            actual = read_id_line(nodes_file, f"{context}/subgraph")
            summary = read_id_line(summary_file, f"{context}/summary")
            expected = replay(target, indptr, indices, rng, sampling["hop"], sampling["max_nodes_per_hop"])
            require(actual == expected, f"Independent sampling replay mismatch: {context}")
            require(actual[:root_count] == target.tolist(), f"Root prefix mismatch: {context}")
            require(all(0 <= node < n for node in actual), f"Auxiliary or invalid vertex ID: {context}")
            require(summary == target.tolist() + [len(actual) + auxiliary],
                    f"Summary roots/total-node count mismatch: {context}")
            unique = len(set(actual))
            expected_item = dict(
                item_index=index, root_0=int(target[0]),
                root_1=int(target[1]) if root_count == 2 else None,
                label=int(snapshot["test_labels"][index]),
                source_item_id=int(snapshot["source_item_ids"][index]),
                real_nodes=len(actual), auxiliary_nodes=auxiliary,
                total_nodes=len(actual) + auxiliary, unique_real_nodes=unique,
            )
            require(item_rows[index] == expected_item, f"items.csv mismatch: {context}")
            total_real += len(actual)
            total_unique += unique
            duplicate_items += unique != len(actual)
            minimum = len(actual) if minimum is None else min(minimum, len(actual))
            maximum = max(maximum, len(actual))
            if (index + 1) % 10000 == 0:
                print(f"{task}: independently verified {index + 1:,}/{count:,} items", flush=True)
        require(nodes_file.read(1) == "", f"Extra subgraph lines: {task}")
        require(summary_file.read(1) == "", f"Extra summary lines: {task}")
    statistics = dict(total_real_node_rows=total_real, items_with_duplicate_ids=duplicate_items,
                      min_real_nodes=minimum, max_real_nodes=maximum, mean_real_nodes=total_real / count)
    for key, actual in statistics.items():
        require(record[key] == actual, f"Manifest/actual statistics mismatch: {task}/{key}")
    print(f"{task}: PASS, {count:,} items", flush=True)
    return dict(
        passed=True, num_test_items=count, summary_columns=root_count + 1,
        auxiliary_nodes_per_item=auxiliary, total_real_node_rows=total_real,
        total_per_item_unique_nodes=total_unique, items_with_duplicate_ids=duplicate_items,
        min_real_nodes=minimum, max_real_nodes=maximum, mean_real_nodes=total_real / count,
        elapsed_seconds=round(time.monotonic() - started, 3),
    )


def validate():
    manifest_path = HERE / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    require(manifest["schema"] == 1, "Unsupported manifest schema")
    require(manifest["summary_columns"] == SUMMARY_COLUMNS, "Unexpected summary column definitions")
    require(set(manifest["tasks"]) == set(TASKS), "Manifest must contain all six tasks")
    require(manifest["total_test_items"] == sum(TEST_COUNTS.values()) == 82884,
            "Manifest must contain all 82,884 test items")
    checked_file(manifest["code"])
    provenance = json.loads(checked_file(manifest["input_provenance"]).read_text(encoding="utf-8"))
    require(provenance["schema_version"] == 1 and set(provenance["tasks"]) == set(TASKS),
            "Unexpected input provenance schema/tasks")
    for task in TASKS:
        require(manifest["tasks"][task]["num_test_items"] == TEST_COUNTS[task],
                f"Manifest full-test item count mismatch: {task}")
        for key in ("path", "sha256"):
            require(provenance["tasks"][task][key] == manifest["tasks"][task]["input"][key],
                    f"Input provenance/manifest mismatch: {task}/{key}")
    sampling = manifest["sampling"]
    for key in ("seed", "hop", "max_nodes_per_hop"):
        require(type(sampling[key]) is int, f"Noninteger sampling setting: {key}")
    require(0 <= sampling["seed"] < 2**32, "Invalid RandomState seed")
    require(sampling["hop"] > 0 and sampling["max_nodes_per_hop"] > 0, "Invalid sampling bounds")
    require(sampling["replace"] is True, "OFA sampling must use replacement")
    items = read_items(manifest["items_csv"])
    results = {task: validate_task(task, manifest["tasks"][task], items[task], sampling)
               for task in TASKS}
    return dict(
        passed=True, manifest_sha256=sha256(manifest_path),
        validation_method="Independent CSR row-index traversal with Python sets and sorted candidates; full RNG replay",
        checks=["input/output/code/provenance SHA256", "input provenance alignment and known full-test counts",
                "integer format and exact line counts", "every sampled ID and its order",
                "root prefix and vertex ID range", "summary endpoints and auxiliary-inclusive size",
                "items.csv coverage, labels, source item IDs and counts", "manifest aggregate statistics"],
        total_test_items=sum(result["num_test_items"] for result in results.values()), tasks=results,
    )


def plot_distribution():
    """Connect exact integer-size frequencies in one six-panel figure."""
    os.environ["MPLCONFIGDIR"] = str(HERE / ".mplconfig")
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib import font_manager, ticker

    manifest = json.loads((HERE / "manifest.json").read_text(encoding="utf-8"))
    sizes = {}
    for task in TASKS:
        record = manifest["tasks"][task]
        path = checked_file(record["outputs"]["summary"])
        summary = np.loadtxt(path, dtype=np.int64, ndmin=2)
        expected_columns = 3 if task in PAIR_TASKS else 2
        require(summary.shape == (TEST_COUNTS[task], expected_columns),
                f"Incomplete summary for plotting: {task}")
        sizes[task] = summary[:, -1]
    # Include every integer, even zero-frequency sizes; only label sparse ticks.
    x_max = int(np.ceil(max(values.max() for values in sizes.values()) / 50) * 50)
    x = np.arange(x_max + 1)
    frequencies = {task: np.bincount(values, minlength=len(x)) for task, values in sizes.items()}
    for task, counts in frequencies.items():
        require(int(counts.sum()) == TEST_COUNTS[task], f"Frequency total mismatch: {task}")
    csv_path = HERE / "subgraph_size_distribution.csv"
    with csv_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["task", "vertex_count_including_auxiliary", "subgraph_count"])
        for task in TASKS:
            writer.writerows((task, int(size), int(count)) for size, count in zip(x, frequencies[task]))

    font = Path("/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc")
    if font.is_file():
        font_manager.fontManager.addfont(str(font))
        plt.rcParams["font.family"] = font_manager.FontProperties(fname=str(font)).get_name()
    plt.rcParams.update({
        "axes.unicode_minus": False, "font.size": 12,
        "axes.spines.top": False, "axes.spines.right": False,
        "pdf.fonttype": 42, "ps.fonttype": 42,
    })
    labels = ["Cora_node", "Cora_link", "Pubmed_node", "Pubmed_link", "Arxiv", "WN18RR"]
    colors = ["#4477AA", "#338D9D", "#608E43", "#AF8737", "#8860A5", "#B75C52"]
    fig, axes = plt.subplots(2, 3, figsize=(17, 9.5))
    for index, (ax, task, label, color) in enumerate(zip(axes.flat, TASKS, labels, colors)):
        counts = frequencies[task]
        ax.plot(x, counts, color=color, linewidth=1.8, solid_joinstyle="round", zorder=3)
        ax.fill_between(x, counts, color=color, alpha=.12, linewidth=0, zorder=2)
        ax.set_title(f"({chr(97 + index)}) {label}", loc="left", fontsize=16, pad=14)
        ax.text(1, 1.045, f"{TEST_COUNTS[task]:,} 个子图", transform=ax.transAxes,
                ha="right", va="bottom", fontsize=11, color="#64748B")
        ax.set_xlim(0, x_max)
        ax.set_ylim(0, int(counts.max()) * 1.15)
        ax.set_xticks(np.arange(0, x_max + 1, 50))
        ax.yaxis.set_major_locator(ticker.MaxNLocator(nbins=5, integer=True))
        ax.yaxis.set_major_formatter(ticker.StrMethodFormatter("{x:,.0f}"))
        ax.set_xlabel("顶点数量", labelpad=8)
        ax.set_ylabel("子图个数", labelpad=8)
        ax.grid(axis="y", color="#DEE5ED", linewidth=.8, zorder=0)
        ax.tick_params(axis="both", colors="#334155", labelsize=11)
        for spine in ("left", "bottom"):
            ax.spines[spine].set_color("#AAB8C5")
        if task == "wn18rr":
            sampling = manifest["sampling"]
            cap = (sampling["hop"] * sampling["max_nodes_per_hop"]
                   + manifest["tasks"][task]["num_roots"] + manifest["tasks"][task]["auxiliary_nodes"])
            if cap <= x_max and counts[cap] > 0:
                ax.annotate(f"采样上限 {cap}\n{counts[cap]:,} 个子图", xy=(cap, counts[cap]),
                            xytext=(-20, -3), textcoords="offset points", ha="right", va="top",
                            fontsize=10, color=color,
                            arrowprops=dict(arrowstyle="-", color=color, lw=.8))
    fig.suptitle("六任务测试子图的顶点数量分布", x=.07, y=.98, ha="left", fontsize=23)
    fig.subplots_adjust(left=.07, right=.985, top=.89, bottom=.08, hspace=.48, wspace=.26)
    for extension in ("png", "pdf"):
        path = HERE / f"subgraph_size_distribution.{extension}"
        fig.savefig(path, dpi=220, facecolor="white")
        print(f"Saved {path}", flush=True)
    plt.close(fig)
    print(f"Frequency sums verified: {sum(int(c.sum()) for c in frequencies.values()):,} subgraphs; {csv_path}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plot-only", action="store_true",
                        help="Plot exact total-vertex frequencies from the six saved summaries")
    args = parser.parse_args()
    if args.plot_only:
        plot_distribution()
        return
    started = time.monotonic()
    report = dict(passed=False)
    try:
        report = validate()
        print(f"All six tasks PASS: {report['total_test_items']:,} items", flush=True)
    except Exception as exc:
        report["error"] = f"{type(exc).__name__}: {exc}"
        raise
    finally:
        report["validated_at"] = datetime.now(timezone(timedelta(hours=8))).isoformat(timespec="seconds")
        report["elapsed_seconds"] = round(time.monotonic() - started, 3)
        temporary = HERE / "validation.json.tmp"
        temporary.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        temporary.replace(HERE / "validation.json")


if __name__ == "__main__":
    main()
