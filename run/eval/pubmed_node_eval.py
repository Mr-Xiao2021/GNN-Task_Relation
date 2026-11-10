"""pubmed_node: load the README FP32 checkpoint and evaluate the test split."""
import os
import sys
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

from run.eval.eval_utils import (
    build_fp32_data, evaluate_test, load_fp32_model, parse_eval_params,
    print_test_result, setup_inference,
)

TASK_NAME = "pubmed_node"
# README 中按验证集选出的 FP32 best；可用 --checkpoint 指定同任务的其他权重。
DEFAULT_CHECKPOINT = PROJECT_ROOT / (
    "outputs/heat_pubmed_resume150_20261107_122357/pubmed_node/artifacts/FP32/best_model.pt"
)


def build_data(params, encoder):
    return build_fp32_data(TASK_NAME, params, encoder)


def eval_pubmed_node(model, datasets, params, device):
    return evaluate_test(model, datasets["test"], params, device)


def main(params):
    device, encoder = setup_inference(params)
    try:
        datasets = build_data(params, encoder)
    finally:
        encoder.flush_model()
    model = load_fp32_model(params, device)
    result = eval_pubmed_node(model, datasets, params, device)
    print_test_result(TASK_NAME, result)
    return result


def parse_params(argv=None):
    return parse_eval_params(TASK_NAME, DEFAULT_CHECKPOINT, argv)


if __name__ == "__main__":
    started = time.perf_counter()
    os.chdir(PROJECT_ROOT)
    main(parse_params())
    print(f"{TASK_NAME} Total seconds: {time.perf_counter() - started:.2f}")

