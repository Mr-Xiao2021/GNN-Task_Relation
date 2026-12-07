# Lab 1：三种文本编码精度策略

六个任务：Cora Node、Cora Link、PubMed Node、PubMed Link、Arxiv、WN18RR。所有已完成实验使用同一任务的固定测试子图、离线文本特征与 FP32 GNN 权重；普通节点的策略同时覆盖预测目标和邻居，辅助、类别、提示和边特征保持 FP32。

| 实验目录 | 普通节点精度策略 | 已完成结果 | 入口 |
| --- | --- | --- | --- |
| [select_quant](select_quant/README.md) | 选中度数组使用 A8W8 / A4W4 / 置零，其他组 FP32 | 六任务各 30 行，共 180 行 | [结果](select_quant/results)、[图表](select_quant/figures/index.md) |
| [escape_quant](escape_quant/README.md) | 选中度数组 FP32，其他组 A8W8 / A4W4 | 六任务各 20 行，共 120 行 | [结果](escape_quant/results)、[图表](escape_quant/figures/index.md) |
| [all_a8w8](all_a8w8/README.md) | 所有普通节点 A8W8 | 六任务各 1 行，共 6 行 | [汇总 CSV](all_a8w8/results/summary.csv)、[各任务结果](all_a8w8/results) |

```text
lab1/
├── select_quant/
│   ├── code/cora/        原 Cora 单任务实现
│   ├── code/multitask/   原六任务编码、数据组织和评估实现
│   ├── results/<任务>/   带策略名称的六任务 CSV
│   ├── runs/             完整原始实验：固定子图、原 CSV、日志和校验记录
│   ├── figures/          当前六张双面板图、单任务 PDF、合并 PDF
│   ├── history/          较早的分开绘图版本与脚本
│   └── run.py / launch.sh / queue.sh
├── escape_quant/
│   ├── code/             评估、来源校验和检查工具
│   ├── results/<任务>/   CSV、日志、基线核验和来源记录
│   ├── figures/          当前六张双面板图及 PDF
│   └── run.py / launch.sh / queue.sh
├── all_a8w8/
│   ├── code/             全节点 A8W8 评估与汇总工具
│   ├── results/          summary.csv 及六任务完整结果
│   └── run.py / launch.sh / queue.sh
├── common/               公共绘图工具
├── provenance/           历史代码、目录迁移清单与校验报告
├── results -> ...        历史结果路径兼容链接
└── figures -> ...        历史图片路径兼容链接
```

## 指标约定

- `delta_acc = 100 × (FP32准确率 − 干预准确率)`，单位为百分点。
- `delta_loss = 干预平均BCE − FP32平均BCE`；BCE 为二元交叉熵。
- 正值表示退化，负值表示改善。链接任务另记录 AUROC。
- 度数从高到低稳定排序，等节点数分十组，同度节点可能跨组；分组来自原实验，不重新划分。
- `all_a8w8` 是当前目录名。其历史 CSV 中 `strategy=uniform_quant`、`condition=a8w8` 保留原样，二者指向同一个全节点 A8W8 实验。

## 使用方式

以下命令均从项目根目录运行。只查看全节点 A8W8 汇总：

```bash
python3 run/mix_precision_exp/lab1/all_a8w8/code/summarize.py \
  run/mix_precision_exp/lab1/all_a8w8/results
```

从已有 CSV 重新绘图：

```bash
/data1/xxr_data/new_conda/ofa/bin/python -B \
  run/mix_precision_exp/lab1/common/plot_strategy_tasks.py --strategy select_quant
/data1/xxr_data/new_conda/ofa/bin/python -B \
  run/mix_precision_exp/lab1/common/plot_strategy_tasks.py --strategy escape_quant
```

对应图表写入各策略的 `figures/`。新推理使用各策略的 `launch.sh`，后台启动双卡；默认输出到带时间戳的新运行目录，具体见各策略说明。

## 数据与来源

共享的 Transformer 特征缓存仍在 `run/mix_precision_exp/{fp32,a8w8,a4w4,a10w8}/<数据集>/`，不在每套实验内复制。

整理保留了全部已完成 CSV、采样、日志及 manifest 的原始内容。历史 manifest 中的生成路径、源码哈希和策略字段是实验来源记录，不做文本替换；目录迁移清单记录旧路径与新位置。旧 `lab1/results/` 和 `lab1/figures/` 入口通过软链接继续支持查看已发布的结果和图片，无重复大文件。

历史已完成运行作为固定记录读取。目录改变及新入口的源码改变可能使旧运行的断点指纹不同；新运行使用新输出目录，不覆盖历史记录。新增运行之间仍可按相同目录、相同输入与代码断点恢复。
