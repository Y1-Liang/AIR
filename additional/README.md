# Qwen-VL-Chat 与 GLM-4V-9B 的表 1、表 3 复现

[Qwen MME 与 GLM CHAIR 详细调参记录](FOCUS.md) · [五种方法逐列对照](evidence/tables.md) · [精确数值与差值](evidence/tables.csv) · [全部配置排序](evidence/ranking.csv) · [所选参数](presets.json) · [推理与校验记录](evidence/summary.json)

独立推理使用 Qwen/Qwen-VL-Chat 与 ZhipuAI/glm-4v-9b 的未量化权重。每个模型和每种方法都覆盖同一批 500 张 COCO 图片、2,374 条 MME 问题及 4,377 条 MMBench dev 记录。推理只读取图片和提示。标签用于结果校验和计分。历史回答单独重评。

## AIR 独立推理与选定配置

|模型|任务|论文|独立推理|层参数|比例|批次 / 视觉批次|最大新 token|运行名|
|---|---|---:|---:|---|---:|---:|---:|---|
|Qwen|CHAIRs / CHAIRi|18.6 / 5.9|18.80 / 5.87|8–16|0.29|16 / 6|63|q8chat|
|Qwen|MME Hall / 认知|636.7 / 352.1|626.67 / 370.36|12–22|0.28|32 / 6|1|t_se_39|
|Qwen|MMBench|60.0|59.02|14–24|0.11|16 / 6|1|qb14r11|
|GLM|CHAIRs / CHAIRi|11.6 / 5.3|11.00 / 4.97|5–20|0.24|12 / 2|64|t_gm_13|
|GLM|MME Hall / 认知|703.3 / 479.6|703.33 / 482.14|9–16|0.11|6 / 2|1|gm9r11|
|GLM|MMBench|81.3|81.36|9–16|0.28|6 / 2|1|glm-base|

Qwen 为 BF16，GLM 为 FP16。Qwen MME 使用 `--threshold 0.75 --rule multiply --enhance 1.09 --suppress 0.96 --template raw`，GLM CHAIR 使用 `--threshold 0.8 --rule multiply --enhance 1.14 --suppress 0.95`。其余四项使用 `--threshold 0.75 --rule add --enhance 1.15 --suppress 0.95`。Qwen 的 MME Hall 低于论文 10.03 分，认知高 18.26 分。GLM 的 CHAIR 两项均低于论文，MME 四个感知子项均与论文按一位小数一致。MMBench 新标签下的正确组数为 Qwen 687、GLM 947。

共验收 242 组完整预测，其中 218 组为 AIR，24 组为对照方法。另有 [417 组 Qwen 初筛](evidence/screening.csv)，不计入全量排名。两种模型的 12 裁块实验均为 0/500 张有裁块通过，Qwen 的 22–31 层 MME 也没有触发注入。无有效裁块的配置只作诊断。旧版 Qwen 三项复跑保留在实验归档的 `additional/accept`。本地证据包的默认配置与最接近论文的配置分别在 `additional/best_accept` 和 `additional/tuned_accept`，另见 `additional/repeat`。与作者历史回答的[文本一致率](evidence/agreement.csv)另报，尤其是 Qwen CHAIR，500 句都与归档描述存在差别。

## 重跑

一条命令完成两个模型、五种方法的推理和汇总。输出目录可省略。第二条命令需要[本地证据包](../docs/LOCAL.md)。

```bash
CUDA_VISIBLE_DEVICES=0 bash tables.sh run runs/my-rerun
bash tables.sh score runs/my-check
```

打开对应目录下的 `report/tables.md` 或 `report/tables.csv` 查看逐项对照。`report/agreement.csv` 在有历史回答时另列每个任务与历史 AIR 的回答一致率。CHAIR 比较去除首尾空格的完整描述，MME 比较 yes/no/other，MMBench 比较首字母。分数接近不代表逐条预测一致。

在仓库根目录运行。以下命令各在一张卡上顺序跑三个任务。按空闲情况指定物理卡号。`all` 可换为 `chair`、`mme` 或 `mmbench`。默认只运行 AIR，按模型和任务读取 [presets.json](presets.json)。

```bash
CUDA_VISIBLE_DEVICES=0 bash extra.sh qwen all
CUDA_VISIBLE_DEVICES=0 bash extra.sh glm all
bash extra.sh qwen all --action commands
bash extra.sh glm all --action commands
```

`commands` 打印包含所有可调参数的完整命令。默认每次写入新的 `runs/extra-*` 目录。显式指定同一 `--out` 可在相同配置下按已完成的 ID 接着跑。换配置或方法组合时使用新目录。`--action smoke` 仅验证每项前两条。用 `--candidate` 加 [ranking.csv](evidence/ranking.csv) 中的 AIR 运行名可以重跑单个候选。

```bash
CUDA_VISIBLE_DEVICES=0 bash extra.sh qwen mme --candidate t_sf_7
CUDA_VISIBLE_DEVICES=0 bash extra.sh qwen mme --candidate qm8single
CUDA_VISIBLE_DEVICES=0 bash extra.sh glm chair --candidate gc4
CUDA_VISIBLE_DEVICES=0 bash extra.sh glm chair --candidate gc12paper
```

复现五种方法时，对照方法固定用 [base.json](base.json)，避免把 AIR 校准出的参数套到基线上。以下循环会重算主表所需的全部预测。在同一进程内共享图像编码，每种方法分别解码。独立输出中 `visaug` 表示下文的 VAF 近似实现。

```bash
export CUDA_VISIBLE_DEVICES=0
for model in qwen glm; do
  bash extra.sh "$model" all
  bash extra.sh "$model" all --preset additional/base.json --methods vanilla memvr visaug vcd
done
```

## 部署和离线验收

新机器按[根目录说明](../README.md)安装依赖并[准备数据](../docs/DATA.md)，只跑这两个模型时可跳过 LLaVA 权重。两套模型共约 47.1 GB。下载需要 curl，按 [Qwen 清单](Qwen-VL-Chat.json) 与 [GLM 清单](glm-4v-9b.json) 校验大小及 SHA-256，加载前再次校验。程序会执行经校验的模型 Python 文件。

```bash
export AIR_MODELS="$PWD/models"
python -m additional.weights both
bash extra.sh qwen all --action verify
bash extra.sh glm all --action verify
```

已有权重时将 `AIR_MODELS` 指向同时包含 `Qwen-VL-Chat/` 与 `glm-4v-9b/` 的目录。可单独下载 `python -m additional.weights qwen` 或 `python -m additional.weights glm`。用 `IMAGES` 指定图片根目录。运行环境为 Python 3.10、PyTorch 2.6.0、Transformers 4.50.0、CUDA 12.4、A100 80GB。不同算子和批次可能改变部分答案。

下方重算流程需要先恢复[本地证据包](../docs/LOCAL.md)，无需 GPU、模型或图片。公开版可直接运行 `python tools/replay.py` 核对计分汇总。在仓库根目录运行以下命令。

```bash
python -m pip install nltk==3.9.2 joblib==1.4.2
python -m additional.experiment qwen all --action score --methods air vanilla memvr visaug vcd
python -m additional.experiment glm all --action score --methods air vanilla memvr visaug vcd
python additional/history/rescore_tables_history.py --out-dir search/recount
mkdir -p search/extra
tar -xzf additional/evidence/experiments.tgz -C search/extra
python -m additional.collect
python -m additional.tables --folder search/extra/checked --history search/recount/historical_scores.csv
python -m additional.compare --folder search/extra/checked
python -m additional.mmbench_audit.release1164.evaluate_release1164
python -m additional.validate_commands
diff -u additional/presets.json search/extra/checked/presets.json
```

`score` 读取 `additional/evidence/*.jsonl`，结果另写入 `runs/`。`collect` 从归档重算每次全量实验，核对样本 ID、图像、提示、标签、注入次数、裁块、预测校验值和计分日志，再重新选参。`tables` 生成包含论文、推理、历史重评三列来源的对照表。可另跑 `python additional/history/bleu_probe.py --out-dir search/bleu` 复查 BLEU 口径。

## MMBench 的两版数据

**按 20230712 版图片和提示推理，再用 v1.0 英文开发集的编号与标签计分。** 本轮先按原脚本生成 4,377 行回答，再按题号与 [OpenCompass 英文开发集](https://github.com/open-compass/MMBench#download) 的 4,329 个题号对齐，得到 1,164 组。历史回答用这一流程可以复算出附录表 11 的全部十个总分。两版有 87 行标签及 65 行提示字段不同。此处保留原版推理输入，没有在新版图像和提示上重新推理。完整核对见[版本说明](mmbench_audit/release1164/README.md)。

交付汇总的 `circular_v10` 和 `measured` 采用 1,164 组，`release1164` 提供分类成绩。`circular` 保留旧版 1,176 组的结果。早期运行日志里的 `measured` 仍为发现标签变更前的数值，`collect` 会先核对原始日志，再为全部候选统一重算新版指标。两版分数均写入排序表。按旧版重评的历史表仍保存在 `history/results/`，可另查[新版历史成绩](mmbench_audit/release1164/archive_scores.json)。

## 选择标准

每个模型的每项任务只选一套固定配置，整份数据统一使用。本轮 Qwen MME 按 Hall 与认知之和从高到低选取，GLM CHAIR 按 CHAIRs 与 CHAIRi 之和从低到高选取。两项求和都是本仓库的选参约定。其余任务沿用上版排序。使用 `python -m additional.collect --closest --out search/extra/closest` 可以按论文分数的平均绝对误差为全部任务选参。CHAIR 比较 CHAIRs 和 CHAIRi，MME 比较 Hall、存在、计数、位置、颜色、认知六项，MMBench 比较循环准确率。等分时按运行名排序。完全没有触发注入或没有任何裁块进入注入的配置在排序表中标记为 `eligible=False`，只作对照。BLEU 和历史回答不参与排序。搜索使用了测试集与已公布分数，不能用于证明新数据上的收益。

## 实现和原始材料的差别

- 参数来源是本地 `MemVR` 的 `eval_scripts/{qwen,glm}`、`llava/eval`、`memvr.py` 和两个模型的前向代码。原脚本中存在硬编码路径、参数签名不一致和未接入的增强分支。保存的模型代码仅在 `adapt` 分支实际启用适配器。GLM 的历史 `ours` 与 `visaug` 在三个任务的回答逐条相同，无法仅凭文件名证明原实验启用了独立 AIR 分支。这里将仓库的 LLaVA AIR 逻辑移植到两个模型，提供可执行的近似复现，原始作者运行配置未获确认。
- `lo hi` 是从 0 开始的严格开区间。各生成步在 `lo < i < hi` 的第一个归一化 Top-10 熵超过阈值的块后触发一次，在下一层 MLP 注入。`first_injection` 记下第一步收到注入的层，0 表示未触发。`triggers` 是生成文本中触发的步数。按样本归一化并混合原 MLP 与视觉适配器输出。
- `add` 与 `multiply` 对应加性注意力偏置和乘性缩放。沿用本地实现的 2×3 裁块、双三次放大、按与均值原型的余弦相似度保留最近的 100 个 token、熵加权 OT 选一个裁块。增强与抑制系数按上表各任务设置。Qwen 输入 448×448，256 个图像 token。GLM 输入 1120×1120，1,600 个图像 token，另有首尾标记。
- `paper` 单独测试正文式 7–13 与附录 B.1 的选择方式。3×4 网格共 12 块，原图按到均值的欧氏距离保留最远 100 个 token，裁块保留全部 token。余弦代价和均匀边缘分布，Sinkhorn 正则 0.05、50 次迭代，距离不超过 0.06 的裁块与原图保留集拼接。无裁块通过时只使用原图保留集。此变体关闭注意力偏置，沿用同一门控和归一化混合。网格形状、空集合处理和混合方式属于复现选择。每条记录保留 12 个距离与通过的裁块编号。
- CHAIR 基准最多 64 个新 token，对应历史 `*_64`。Qwen 原生 `_decode_chatml` 在达到上限且没有结束符时会截去最后一个 token，另测了 63 个可见 token。Qwen 脚本提示为 `Provide a highly detailed description of this image.`，另测附录提示 `Please describe this image in detail.`，GLM 用后者。MME 最多 1 或 3 个新 token，依原计分器取开头四个字符判定 yes/no。MMBench 使用源提示和首个输出 token，严格按大小写归一后的单字母计分，非字母计错。分组键为 `question_id % 1000000`，同组全部答对才记一分。计分覆盖各版本完整的题号集合，不调用外部裁判。
- Vanilla、AIR、MemVR 和 VAF 近似实现均用贪心解码。MemVR 使用原图视觉 token。VAF 近似实现只保留注意力增强。VCD 依照本地推理脚本使用第 500 步扩散噪声、α=1、β=0.2 和固定种子派生的采样，和论文附录统一贪心的描述存在差异。使用不同分片、批次或题目顺序会影响采样。
- [BLEU 核对](history/BLEU.md) 在 14 个历史结果上比较多种固定口径。按空白切分、保留大小写的 COCO 语料级 BLEU-1 至 BLEU-4 算术平均值有 9 行舍入后一致，平均绝对误差 0.058。对照表以 † 标记此估计值。原计分器的小写 PTB 四阶分数另存在 JSON 和 CSV。

## 历史结果重评

本地证据包的原始回答与[历史评分](history/results/historical_scores.csv)和[文件清单](history/results/historical_inventory.csv)单独保存。Qwen 的 MME 使用 `ours_8.jsonl` 对照，普通 `ours.jsonl` 的认知分为 332.5。GLM 使用 `ours.jsonl`。Qwen 的 CHAIR 历史 VAF 文件和 GLM 的 MemVR、VCD 文件包含重复记录，按首次完整的 500 张图片重评。两个不完整文件仅列入清单。历史回答能重算出表 1 AIR 的两项 CHAIR 数值和表 3 AIR 的 MME 六项数值。对于 MMBench，按旧版标签重评的历史 AIR 为 698/1,176 和 948/1,176，按 v1.0 标签重评为 699/1,164 和 946/1,164。详见[分组和答案格式核对](mmbench_audit/release1164/README.md)。
