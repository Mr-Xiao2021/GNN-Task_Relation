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
import wandb
from torch.utils.data import DataLoader, RandomSampler

import utils
from data.single_graph.gen_data import SingleGraphOFADataset
from gp.utils.utils import combine_dict, load_yaml, merge_mod, set_random_seed, setup_exp
from models.model import BinGraphAttModel, BinGraphModel, PyGRGCNEdge
from ofa_datasets import SubgraphHierDataset
from utils import SentenceEncoder

TASK_NAME = "cora_node"
NUM_CLASSES = 7


def process_label(class_emb, label):
    # 每个类别对应一个 class node，one_hot 标记当前样本的正确类别节点。
    one_hot = torch.zeros((1, len(class_emb)))
    one_hot[0, label] = 1
    return torch.tensor([label]).view(1, -1), class_emb, one_hot


# 构造 Cora 节点任务；dataset 可注入已经完成 FP32/HEAT 编码的数值特征。
# 未传入 dataset 时沿用原缓存加载流程，节点划分和 prompt graph 结构保持原定义。
def build_data(params, encoder=None, dataset=None):
    if dataset is None:
        dataset = SingleGraphOFADataset(
            "Cora", load_texts=False, root="cache_data", encoder=encoder
        )
    graph = dataset.data
    # Cora 节点分类沿用数据集自带的固定 train/valid/test mask。
    split = {
        "train": graph.train_masks[0].nonzero(as_tuple=True)[0],
        "valid": graph.val_masks[0].nonzero(as_tuple=True)[0],
        "test": graph.test_masks[0].nonzero(as_tuple=True)[0],
    }
    prompt = dataset.get_prompt_text_feat("e2e_node")

    # 为一个固定节点划分构造数据集；邻域层数由 params.hop 指定，缺省为 2。
    def make_dataset(split_name):
        # Dataset 在取样时以目标节点为中心采样邻居，再拼接 NOI 和 class nodes。
        return SubgraphHierDataset(
            graph,
            prompt["class_node_text_feat"],
            prompt["prompt_edge_text_feat"],
            prompt["noi_node_text_feat"],
            split[split_name],
            to_undirected=True,
            process_label_func=process_label,
            prompt_edge_list=dataset.get_edge_list("e2e_node"),
            walk_length=None,
            single_prompt_edge=False,
            max_nodes_per_hop=params.max_nodes_per_hop,
            hop=getattr(params, "hop", 2),
        )

    train_dataset = make_dataset("train")
    valid_dataset = make_dataset("valid")
    test_dataset = make_dataset("test")
    return {
        "train": train_dataset,
        "val": valid_dataset,
        "test": test_dataset,
    }


def train_cora_node(model, datasets, params, device):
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

    # 模型为每个 class node 输出一个 logit，训练目标仍是 class-node one-hot 标签。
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
        # 一个 prompt graph 的预测类别就是得分最高的 class node。
        model.eval()
        correct = 0
        total = 0
        with torch.no_grad():
            for batch in loader:
                batch = batch.to(device, non_blocking=True)
                logits = model(batch).view(-1, NUM_CLASSES)
                labels = batch.y.view(-1).to(torch.long)
                correct += (logits.argmax(dim=-1) == labels).sum().item()
                total += batch.num_graphs
        return correct / total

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
            log_data["valid/acc"] = val_metric
            message += f" valid_acc={val_metric:.6f}"
            if params.save_model and val_metric > best_metric:
                best_metric = val_metric
                torch.save(
                    {
                        "epoch": epoch,
                        "model": model.state_dict(),
                        "optimizer": optimizer.state_dict(),
                        "scheduler": scheduler.state_dict(),
                        "valid_acc": val_metric,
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

    if params.load_best: # 位false就用最后一轮
        model.load_state_dict(torch.load(best_path, map_location=device)["model"])

    # 邻居采样可能带随机性，因此保留原逻辑中的重复评估与均值/标准差。
    val_scores = torch.tensor([evaluate(val_loader) for _ in range(params.test_rep)])
    test_scores = torch.tensor([evaluate(test_loader) for _ in range(params.test_rep)])
    val_mean = val_scores.mean().item()
    val_std = val_scores.std(unbiased=False).item()
    test_mean = test_scores.mean().item()
    test_std = test_scores.std(unbiased=False).item()
    print(f"valid_acc:{val_mean:.6f}±{val_std:.6f}")
    print(f"test_acc:{test_mean:.6f}±{test_std:.6f}")
    run.log(
        {
            "final/valid_acc": val_mean,
            "final/test_acc": test_mean,
        },
        step=params.num_epochs + 1,
    )
    run.finish()
    return [val_mean, val_std], [test_mean, test_std]


# 提取原 RGCN + class-node 二分类打分模型，供六任务的 HEAT 实验复用。
# 前端编码实验与原独立训练共用此 FP32 GNN，不接入后端量化。
def build_model(params, device):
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
    return model


# 原独立训练入口：先取得离线文本特征并释放编码器，再调用共享模型工厂训练。
# HEAT 实验直接复用 build_data/build_model，不通过这里启动 ST 校准和位宽搜索。
def main(params):
    device, _ = utils.get_available_devices()
    encoder = SentenceEncoder(
        params.llm_name, batch_size=params.llm_b_size, max_length=params.llm_max_length,
    )
    datasets = build_data(params, encoder)
    encoder.flush_model()
    model = build_model(params, device)
    train_cora_node(model, datasets, params, device)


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
