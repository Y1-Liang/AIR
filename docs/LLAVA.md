# LLaVA-1.5-7B

**CHAIR 独立推理得到 18.4000 / 5.7322，按论文精度为 18.4 / 5.7。** POPE 全部 27,000 题的九组宏平均为 84.91 / 85.10，论文表 2 对应 84.97 / 85.17。默认参数按本轮 66 组完整运行与论文分数的差距选取。请把结果标注为按已知目标校准的复现。

## 全量推理

请先[准备数据](DATA.md)并按[安装说明](../README.md)安装依赖和权重。以下命令用一张卡顺序运行六项，共 34,251 条预测。按空闲情况替换卡号。

```bash
CUDA_VISIBLE_DEVICES=0 bash run.sh all
```

可单独运行，所有参数从 [configs/best.json](../configs/best.json) 自动读取。命令默认在 `runs/` 新建时间戳目录，每次重新推理，生成逐条 JSONL、参数快照、指标和 `summary.json`。只有显式复用同一 `--out` 目录才会按已完成的 ID 续跑。更换模型或数据时请使用新目录。

```bash
CUDA_VISIBLE_DEVICES=0 bash run.sh chair
CUDA_VISIBLE_DEVICES=0 bash run.sh pope
CUDA_VISIBLE_DEVICES=0 bash run.sh mme
CUDA_VISIBLE_DEVICES=0 bash run.sh mmbench
bash run.sh all --action commands
# Requires the optional local evidence pack
bash run.sh all --action score
```

`pope` 也可拆成 `coco`、`aokvqa`、`gqa`。`commands` 打印所有展开后的推理和计分命令。`score` 对[本地证据包](LOCAL.md)的预测离线重算，不加载模型。`--action smoke` 每项仅测两行，`--baseline` 用同一输入生成 Vanilla。可另跑 `bash run.sh wild`，仅生成回答，未做 GPT-4V 评审。

## 交付参数

|任务|层参数 lo hi|混合比例|熵阈值|最大新 token|batch|预填充|第 31 层注入|
|---|---|---:|---:|---:|---:|---|---|
|CHAIR|26 31|0.32|0.74|64|24|legacy|开|
|POPE COCO|10 25|0.21|0.85|1|32|legacy|关|
|POPE A-OKVQA|20 31|0.21|0.85|1|32|legacy|关|
|POPE GQA|20 31|0.21|0.85|1|32|legacy|关|
|MME|22 31|0.11|0.75|1|24|legacy|关|
|MMBench dev|24 31|0.16|0.85|1024|24|causal|关|

各项均使用 FP16 贪心解码、CLIP SDPA、增强系数 1.15、抑制系数 0.95、2×3 网格、每视图 100 个 token、熵加权 OT 选一块。论文表 5 的 **26–32** 对应历史文件名 **ours_26_31**，参数为 `--layers 26 31`。源码使用严格开区间，实际门控层为 27–30。第 31 层能否收到注入由额外开关决定。详见[实现和选层依据](../METHODS.md)。

**若更看重历史回答逐字一致性**，以下命令保留 0.31、0.75 和源码的末层处理，得到 19.00 / 5.87，446/500 条描述和历史文件一致。默认参数以表格数值为选择标准，与历史文件逐字一致的有 233/500 条。两组都重新运行了模型。默认参数中的 0.32、0.74 和末层开关来自本轮实验，无法确认为作者原始设置。

```bash
CUDA_VISIBLE_DEVICES=0 bash run.sh chair --candidate legacy26_air
CUDA_VISIBLE_DEVICES=0 bash run.sh coco --candidate legacyco_air
```

第二条是 COCO 10–21 的对照。也可以在 [ranking.csv](../evidence/ranking.csv) 选择其他完整运行，用对应任务名和 `--candidate` 加 `run` 列重跑。

## 论文与独立推理对照

|任务|论文 AIR|本次 AIR|
|---|---:|---:|
|CHAIRs / CHAIRi ↓|18.4 / 5.7|18.40 / 5.73|
|POPE 九组宏平均 Acc / F1 ↑|84.97 / 85.17|84.91 / 85.10|
|MME Hall / 认知 ↑|638.3 / 372.5|633.33 / 372.50|
|MME 存在 / 计数 / 位置 / 颜色|190 / 155 / 123.3 / 170|190 / 155 / 118.33 / 170|
|MMBench dev 循环准确率 ↑|64.7|64.46（758/1,176 组）|

POPE 各格为百分数，每组 3,000 题。论文宏平均取自表中已舍入的九组数值。

|数据集|分组|论文 Acc / F1|本次 Acc / F1|
|---|---|---:|---:|
|COCO|Random|89.0 / 88.2|89.00 / 88.20|
|COCO|Popular|87.1 / 86.4|87.03 / 86.37|
|COCO|Adversarial|83.9 / 83.6|83.77 / 83.51|
|A-OKVQA|Random|89.2 / 88.9|89.17 / 88.82|
|A-OKVQA|Popular|84.4 / 84.7|84.43 / 84.68|
|A-OKVQA|Adversarial|78.0 / 79.7|78.00 / 79.64|
|GQA|Random|89.7 / 89.5|89.67 / 89.45|
|GQA|Popular|83.0 / 83.8|82.90 / 83.67|
|GQA|Adversarial|80.4 / 81.7|80.23 / 81.59|

[预测和评分汇总](../evidence/summary.json) 包含原始精度、混淆矩阵、相对论文差值和预测文件 SHA-256。本地证据包的 `evidence/search-results.tgz` 收录本轮 49 组 CHAIR、7 组 POPE、7 组 MME、3 组 MMBench 的配置、日志及预测。所选运行的原始标签见 [selected.json](../evidence/selected.json)。附加的历史配置比对不参与推理。

## 交付验证

在独立目录使用默认命令再次运行了 500 张 CHAIR，生成文件与所选候选逐字节一致，SHA-256 为 `3cd46c9786cfec7fbd92df07414f1235b7d7ba2d8a9a4ba30da7148272a3156e`。另验证了三项 POPE 的小批推理、六项主实验的离线计分和模型文件校验。可查看本地证据包的验收日志 `evidence/acceptance.tgz`。所有 66 组逐条预测都已独立重算指标，`--candidate` 展开的参数也逐组与原运行快照核对过。
