import argparse
import os
import sys
import time
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

import torch
import torch_geometric as pyg
import wandb
from torch.utils.data import DataLoader, RandomSampler
from torchmetrics import AUROC

import utils
from data.single_graph.gen_data import SingleGraphOFADataset
from gp.utils.utils import combine_dict, load_yaml, merge_mod, set_random_seed, setup_exp
from models.model import BinGraphAttModel, BinGraphModel, PyGRGCNEdge
from ofa_datasets import SubgraphLinkHierDataset
from utils import SentenceEncoder

TASK_NAME = "pubmed_link"
NUM_CLASSES = 2


def process_label(class_emb, label):
    # 链接预测有“边存在/不存在”两个 class nodes，和 PubMed 的 3 个节点类别无关。
    one_hot = torch.zeros((1, len(class_emb)))
    one_hot[0, label] = 1
    return torch.tensor([label]).view(1, -1), class_emb, one_hot


# 构造 PubMed 链接任务；量化入口注入已编码 dataset、固定正边划分及对应负边。
# 各位宽候选由此共享样本；未提供这些参数时保留原来的加载、划分和负边采样行为。
def build_data(params, encoder=None, dataset=None, split=None, negative_edges=None):
    if dataset is None:
        dataset = SingleGraphOFADataset(
            "Pubmed", load_texts=False, root="cache_data", encoder=encoder
        )
    graph = dataset.data
    # 仅未注入 split 时才沿用原任务的逐边 85%/5%/10% 随机划分。
    if split is None:
        edge_perm = torch.randperm(graph.edge_index.shape[1])
        train_end = int(len(edge_perm) * 0.85)
        valid_end = int(len(edge_perm) * 0.90)
        split = {
            "train": edge_perm[:train_end],
            "valid": edge_perm[train_end:valid_end],
            "test": edge_perm[valid_end:],
        }

    # 消息传递底图只保留训练边，避免 valid/test 目标边泄漏进邻域。
    graph_dict = graph.to_dict()
    graph_dict["edge_index"] = graph.edge_index[:, split["train"]]
    train_graph = pyg.data.Data(**graph_dict)
    prompt = dataset.get_prompt_text_feat("e2e_link")

    # 按划分传入正负边，在训练底图上构造 prompt 图；remove_edge 控制移除当前目标边。
    def make_dataset(split_name, remove_edge):
        # 优先使用外部固定负边，否则由 Dataset 采样；邻域层数缺省为 2。
        return SubgraphLinkHierDataset(
            train_graph,
            prompt["class_node_text_feat"],
            prompt["prompt_edge_text_feat"],
            prompt["noi_node_text_feat"],
            graph.edge_index[:, split[split_name]].T.numpy(),
            remove_edge=remove_edge,
            hop=getattr(params, "hop", 2),
            negative_edges=None if negative_edges is None else negative_edges[split_name],
            to_undirected=True,
            process_label_func=process_label,
            prompt_edge_list=dataset.get_edge_list("e2e_link"),
            walk_length=None,
            max_nodes_per_hop=params.max_nodes_per_hop,
        )

    # 训练正边本就在底图中，需要从对应 prompt graph 移除；验证/测试边不在底图中。
    train_dataset = make_dataset("train", remove_edge=True)
    valid_dataset = make_dataset("valid", remove_edge=False)
    test_dataset = make_dataset("test", remove_edge=False)
    return {
        "train": train_dataset,
        "val": valid_dataset,
        "test": test_dataset,
    }


def train_pubmed_link(model, datasets, params, device):
    # sample_size>0 时沿用原来的有放回采样，否则每个 epoch 打乱并遍历完整训练集。
    train_sampler = None
    if params.train_sample_size > 0:
        train_sampler = RandomSampler(
            datasets["train"],
            replacement=True,
            num_samples=params.train_sample_size,
        )
    train_loader = DataLoader(
        datasets["train"],
        batch_size=params.batch_size,
        sampler=train_sampler,
        shuffle=train_sampler is None,
        drop_last=False,
        num_workers=params.num_workers,
        collate_fn=datasets["train"].get_collate_fn(),
        pin_memory=device.type == "cuda",
    )
    eval_batch_size = getattr(params, "eval_batch_size", params.batch_size)
    val_loader = DataLoader(
        datasets["val"],
        batch_size=eval_batch_size,
        shuffle=False,
        drop_last=False,
        num_workers=params.num_workers,
        collate_fn=datasets["val"].get_collate_fn(),
        pin_memory=device.type == "cuda",
    )
    test_loader = DataLoader(
        datasets["test"],
        batch_size=eval_batch_size,
        shuffle=False,
        drop_last=False,
        num_workers=params.num_workers,
        collate_fn=datasets["test"].get_collate_fn(),
        pin_memory=device.type == "cuda",
    )

    # 两个 class-node logits 分别监督“无边/有边”，保持原来的 BCE 训练目标。
    loss_fn = torch.nn.BCEWithLogitsLoss()
    optimizer = torch.optim.Adam(
        model.parameters(), lr=params.lr, weight_decay=params.l2
    )
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, 15, 0.5)
    best_metric = float("-inf")
    best_path = Path(params.exp_dir) / "best_model.pt"
    last_path = Path(params.exp_dir) / "last_model.pt"
    run = wandb.init(
        project="full_cdm",
        name=params.exp_name,
        dir=params.exp_dir,
        mode="offline" if params.offline_log else "online",
    )

    def evaluate(loader):
        # AUC 使用 softmax 后“有边”类别的概率作为正类分数。
        model.eval()
        metric = AUROC(task="binary").to(device)
        with torch.no_grad():
            for batch in loader:
                batch = batch.to(device, non_blocking=True)
                logits = model(batch).view(-1, NUM_CLASSES)
                scores = torch.softmax(logits, dim=-1)[:, -1]
                metric.update(scores, batch.y[:, -1].to(torch.long))
        return metric.compute().item()

    for epoch in range(1, params.num_epochs + 1):
        model.train()
        loss_sum = 0.0
        sample_count = 0
        for batch in train_loader:
            batch = batch.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            output = model(batch)
            labels = batch.bin_labels[batch.true_nodes_mask]
            valid = labels == labels
            loss = loss_fn(output.view(-1)[valid], labels[valid])
            loss.backward()
            optimizer.step()
            loss_sum += loss.item() * batch.num_graphs
            sample_count += batch.num_graphs

        scheduler.step()
        train_loss = loss_sum / sample_count
        log_data = {"train/loss": train_loss, "epoch": epoch}
        message = f"epoch {epoch:03d} train_loss={train_loss:.6f}"

        # 验证指标同时用于选择可选的 best checkpoint。
        if epoch % params.val_interval == 0:
            val_metric = evaluate(val_loader)
            log_data["valid/auc"] = val_metric
            message += f" valid_auc={val_metric:.6f}"
            if params.save_model and val_metric > best_metric:
                best_metric = val_metric
                torch.save(
                    {
                        "epoch": epoch,
                        "model": model.state_dict(),
                        "optimizer": optimizer.state_dict(),
                        "scheduler": scheduler.state_dict(),
                        "valid_auc": val_metric,
                    },
                    best_path,
                )

        if params.save_model:
            torch.save(
                {
                    "epoch": epoch,
                    "model": model.state_dict(),
                    "optimizer": optimizer.state_dict(),
                    "scheduler": scheduler.state_dict(),
                },
                last_path,
            )
        run.log(log_data, step=epoch)
        print(message)

    if params.load_best:
        model.load_state_dict(torch.load(best_path, map_location=device)["model"])

    # 重新采样 prompt 邻域后重复评估，并报告均值与标准差。
    val_scores = torch.tensor([evaluate(val_loader) for _ in range(params.test_rep)])
    test_scores = torch.tensor([evaluate(test_loader) for _ in range(params.test_rep)])
    val_mean = val_scores.mean().item()
    val_std = val_scores.std(unbiased=False).item()
    test_mean = test_scores.mean().item()
    test_std = test_scores.std(unbiased=False).item()
    print(f"valid_auc:{val_mean:.6f}±{val_std:.6f}")
    print(f"test_auc:{test_mean:.6f}±{test_std:.6f}")
    run.log(
        {
            "final/valid_auc": val_mean,
            "final/test_auc": test_mean,
        },
        step=params.num_epochs + 1,
    )
    run.finish()
    return [val_mean, val_std], [test_mean, test_std]


def main(params):
    device, _ = utils.get_available_devices()
    # 这里只使用离线文本 embedding，不进入 PEFT 或端到端文本编码分支。
    encoder = SentenceEncoder(
        params.llm_name,
        batch_size=params.llm_b_size,
        max_length=params.llm_max_length,
    )
    datasets = build_data(params, encoder)
    encoder.flush_model()

    out_dim = params.emb_dim + (params.rwpe if params.rwpe is not None else 0)
    gnn = PyGRGCNEdge(
        params.num_layers,
        5,
        out_dim,
        out_dim,
        drop_ratio=params.dropout,
        JK=params.JK,
    )
    model_class = BinGraphAttModel if params.JK == "none" else BinGraphModel
    model = model_class(
        model=gnn,
        llm_name=params.llm_name,
        outdim=out_dim,
        task_dim=1,
        add_rwpe=params.rwpe,
        dropout=params.dropout,
    ).to(device)
    train_pubmed_link(model, datasets, params, device)


def parse_params():
    parser = argparse.ArgumentParser()
    parser.add_argument("--override")
    parser.add_argument("--num_epochs", type=int)
    parser.add_argument("--batch_size", type=int)
    parser.add_argument("--llm_name")
    parser.add_argument("--llm_b_size", type=int)
    parser.add_argument("--llm_max_length", type=int)
    parser.add_argument("opts", nargs=argparse.REMAINDER)
    args = parser.parse_args()
    configs = [load_yaml(PROJECT_ROOT / "configs" / "default_config.yaml")]
    if args.override:
        configs.append(load_yaml(args.override))
    values = merge_mod(combine_dict(*configs), args.opts)
    # 显式命令行参数优先于默认配置、override YAML 和 opts。
    for name in ("num_epochs", "batch_size", "llm_name", "llm_b_size", "llm_max_length"):
        value = getattr(args, name)
        if value is not None:
            values[name] = value
    values["task_names"] = TASK_NAME
    values["load_texts"] = False
    values["exp_name"] = f"{TASK_NAME}_{values['llm_name']}_{datetime.now():%y%m%d%H%M%S}"
    setup_exp(values)
    params = SimpleNamespace(**values)
    return params


if __name__ == "__main__":
    start_time = time.perf_counter()
    os.chdir(PROJECT_ROOT)
    params = parse_params()
    set_random_seed(params.seed)
    torch.set_float32_matmul_precision("high")
    print(params)
    main(params)
    print(f"{TASK_NAME} Total seconds: {time.perf_counter() - start_time:.2f}")
