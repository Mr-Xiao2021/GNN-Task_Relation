"""Post-training evaluation for Fig.4, Fig.12 and saved frontend configurations."""
import torch
from torch.utils.data import DataLoader
from torchmetrics.functional.classification import binary_auroc

from gp.utils.utils import set_random_seed


# 只在原 train_<task>() 完成后评估；同一 repeat 固定采样种子，统一返回 Accuracy/Link AUC。
# 后续候选会重新设置训练种子，因此不保存或恢复训练 RNG，也不维护续训状态。
def evaluate(model, dataset, params, device):
    model.eval()
    loader = DataLoader(
        dataset,
        batch_size=params.eval_batch_size,
        shuffle=False,
        num_workers=params.num_workers,
        collate_fn=dataset.get_collate_fn(),
        pin_memory=device.type == "cuda",
    )
    results = []
    with torch.no_grad():
        for repeat in range(params.test_rep):
            set_random_seed(params.seed + 10000 + repeat)
            predictions, targets = [], []
            for batch in loader:
                batch = batch.to(device, non_blocking=True)
                predictions.append(
                    model(batch).reshape(-1, params.num_classes).cpu()
                )
                targets.append(batch.y.reshape(-1).long().cpu())
            logits, labels = torch.cat(predictions), torch.cat(targets)
            result = dict(accuracy=(logits.argmax(-1) == labels).double().mean().item())
            if params.metric_name == "auc":
                result["auc"] = binary_auroc(logits.softmax(-1)[:, 1], labels).item()
            results.append(result)
    return {
        key: sum(row[key] for row in results) / params.test_rep
        for key in results[0]
    }
