# Qwen MME 与 GLM CHAIR 调参记录

[完整运行排名](evidence/ranking.csv) · [Qwen 初筛](evidence/screening.csv) · [表 1、表 3](evidence/tables.md) · [默认参数](presets.json) · [与历史回答的一致率](evidence/agreement.csv)

本轮新增 62 组 Qwen MME 和 101 组 GLM CHAIR 全量实验，另做了 417 组 Qwen 初筛。默认保留综合分数较好的配置。以下两条命令与默认值相同，包含全部可调参数。

```bash
CUDA_VISIBLE_DEVICES=0 bash extra.sh qwen mme --layers 12 22 --ratio 0.28 --threshold 0.75 --rule multiply --enhance 1.09 --suppress 0.96 --batch 32 --vision-batch 6 --cap 1 --dtype bfloat16 --template raw
CUDA_VISIBLE_DEVICES=0 bash extra.sh glm chair --layers 5 20 --ratio 0.24 --threshold 0.8 --rule multiply --enhance 1.14 --suppress 0.95 --batch 12 --vision-batch 2 --cap 64 --dtype float16 --prompt 'Please describe this image in detail.'
```

## Qwen-VL-Chat 的 MME

|运行|Hall|存在|计数|位置|颜色|认知|六项平均绝对误差|
|---|---:|---:|---:|---:|---:|---:|---:|
|论文表 3|636.7|185|145|126.7|180|352.1|—|
|上版 qm8single|611.67|180|140|131.67|160|346.43|10.95|
|原脚本格式 t_sf_7|621.67|180|135|131.67|175|352.86|6.79|
|列表格式 t_sg_4，误差最小|621.67|180|135|131.67|175|351.79|6.72|
|原脚本格式 t_se_39，当前默认|626.67|180|135|136.67|175|370.36|9.71|

默认配置的 Hall 比上版高 15 分。位置和颜色分别提高了 5 和 15 分，计数下降了 5 分。认知高于论文 18.26 分，Hall 仍低 10.03 分。默认配置首步均在第 14 层注入，2,374 题都选到了裁块。t_sf_7 和 t_sg_4 同时改变了比例和注意力系数，不能把分数差归因于图片前缀。

共做了 417 组初筛，17 组入围全量复跑，另有首轮 45 组完整推理。入围后有 14 组的 500 条文本逐条一致。列表格式的 t_sd_8、t_sd_13、t_sd_30 分别有 7、4、6 条 yes/no/other 判定发生变化，首步注入层和裁块一致，具体原因未确定。保留了两次结果，按全量结果排名。两套误差较小的配置 t_sg_4 和 t_sf_7 均通过单独启动进程、重新加载模型和图像的全量重复推理，预测文件各自的 SHA-256 与搜索结果相同。

## GLM-4V-9B 的 CHAIR

|运行|层区间参数|比例|阈值|CHAIRs|CHAIRi|有幻觉的描述|
|---|---|---:|---:|---:|---:|---:|
|论文表 1|—|—|—|11.6|5.3|58 / 500|
|上版 gc9r11|9–16|0.11|0.75|12.8|5.3651|64 / 500|
|乘性缩放 t_ge_4|5–20|0.24|0.80|11.2|5.1724|56 / 500|
|加性偏置 t_gr_7|22–35|0.11|0.75|11.6|5.2122|58 / 500|
|误差最小 t_gt_3|22–35|0.11|0.74|11.6|5.2592|58 / 500|
|当前默认 t_gm_13|5–20|0.24|0.80|11.0|4.9699|55 / 500|

默认配置 500 张图均在首步第 7 层注入。与 t_ge_4 相比，仅将增强系数从 1.15 调到 1.14。与上版相比，出现幻觉的描述从 64 条降至 55 条。

若要对齐论文，使用下方 t_gt_3。在 22–35 层把阈值从 0.75 调到 0.74 后，出现幻觉的描述总数保持 58，CHAIRi 从 5.2122 变为 5.2592，按论文精度两项均一致。阈值 0.735 的 t_gt_5 取得相同两项分数，按运行名选 t_gt_3。

```bash
CUDA_VISIBLE_DEVICES=0 bash extra.sh glm chair --layers 22 35 --ratio 0.11 --threshold 0.74 --rule add --enhance 1.15 --suppress 0.95 --batch 12 --vision-batch 2 --cap 64 --dtype float16 --prompt 'Please describe this image in detail.'
```

## 复跑两项实验

在仓库根目录运行。在新机器上先按照[环境与数据说明](README.md#部署和离线验收)准备图片、权重和环境。以下命令各占一张 GPU，可以顺序执行。每次会新建输出目录。

```bash
CUDA_VISIBLE_DEVICES=0 bash extra.sh qwen mme
CUDA_VISIBLE_DEVICES=0 bash extra.sh glm chair
bash extra.sh qwen mme --action commands
bash extra.sh glm chair --action commands
```

前两条命令从图像重新推理，后两条只打印完整命令。可用 `--candidate` 指定排序表里的其他完整运行，例如对比上版默认参数。

```bash
CUDA_VISIBLE_DEVICES=0 bash extra.sh qwen mme --candidate qm8single
CUDA_VISIBLE_DEVICES=0 bash extra.sh glm chair --candidate gc9r11
```

两套更接近论文的 Qwen 配置如下。第一条使用模型列表格式，第二条沿用本地脚本的图片标记。

```bash
CUDA_VISIBLE_DEVICES=0 bash extra.sh qwen mme --layers 12 22 --ratio 0.08 --threshold 0.75 --rule multiply --enhance 1.06 --suppress 0.97 --batch 32 --vision-batch 6 --cap 1 --dtype bfloat16 --template list
CUDA_VISIBLE_DEVICES=0 bash extra.sh qwen mme --layers 12 22 --ratio 0.12 --threshold 0.75 --rule multiply --enhance 1.04 --suppress 0.99 --batch 32 --vision-batch 6 --cap 1 --dtype bfloat16 --template raw
```

## 选择方法

本轮先依据已知论文目标和基准评分搜索，再从全量实验中选择综合分数较好的配置。每个任务只选一套参数，所有样本统一推理。历史回答只用于另外的对照分析。无法据此确定原作者的超参数或估计未见样本上的收益。AIR 是依据本地代码移植到两个模型的近似实现。

- Qwen 默认最大化 Hall 与认知之和。初筛与对齐论文时，用 Hall、存在、计数、位置、颜色、认知六列的平均绝对误差。Hall 是四个感知子项的和。初筛覆盖表 3 对应的全部 8 个类别、500 道题，保留原完整数据集的组批顺序。其余类别不参与这六项指标。入围配置重新跑 2,374 题，只有全量结果参与最终排序。
- GLM 每组固定使用同一批 500 张图、同一提示和 64 个新 token 上限。默认最小化 CHAIRs 与 CHAIRi 之和，对齐论文时按两项平均绝对误差排序。CHAIRs 每张图相差 0.2 个百分点，CHAIRi 按幻觉物体提及次数占比计分。BLEU 近似值不参与选择。
- 上述两种求和仅用于本次选择默认值。排序表中的 `selection` 和 `selection_value` 记录准则与数值，`mae` 保留与论文的平均绝对误差。可在解开归档后运行 `python -m additional.collect --closest --out search/extra/closest` 复算最接近论文的版本。
- 排序使用未提前舍入的分数，误差相同时按运行名排序。没有注入或没有有效裁块的配置只作诊断。参数 `--layers lo hi` 表示从 0 开始的严格开区间，满足熵门限后在下一层 MLP 注入。实际首步注入层见 [summary.json](evidence/summary.json) 中的 `first_step_layers`。
- Qwen 的 `--template raw` 沿用本地脚本的图片标记、换行和题目。`--template list` 调用模型分词器的 `from_list_format`，在图片标记前加上 `Picture 1:` 和一个空格。题目正文和评分规则相同。老版配置缺少此字段时按 `raw` 读取。

## 搜索记录

|阶段|计划与运行名|用途|
|---|---|---|
|首轮完整推理|[focus.json](focus.json) 中的 qa–qc、ga–ge|Qwen 45 组、GLM 25 组，改变层区间、比例、门限、注意力规则及强度|
|Qwen 初筛|[screen.json](screen.json)、[templates.json](templates.json)、[thresholds.json](thresholds.json)、[zoom.json](zoom.json)|原脚本格式、模型列表格式、门限及较优层区间周边的对照|
|GLM 后续完整推理|[refine.json](refine.json)、[multiply.json](multiply.json)、[near.json](near.json)、[gates.json](gates.json)|围绕 22–35 层加性偏置与 5–20 层乘性缩放，进一步检查 0.11 附近的比例和熵门限|
|Qwen 入围复跑|[原格式](final_raw.json)、[列表格式](final_list.json)、[阈值](final_thresholds.json)、[两种格式的细调](final_zoom.json)|入围运行保留初筛编号，原始预测分目录保存|

同一批次的多组参数只共享冻结的图像编码和裁块选择，解码及触发判断逐组执行。跨卡 GLM 任务按完整批次轮流分配，不改变批次形状。合并脚本核对每片参数、图片编号和顺序，再按原顺序恢复整份结果。三组 Qwen 对照从 1 个 token 扩到 3 个 token 后，部分输出中的标点有变化。1,500 条 yes/no/other 判定、首步注入层和裁块记录均一致。

## 离线核验

默认配置和对齐论文的两套配置均已独立复跑。Qwen 在新进程里单卡运行，GLM 按完整批次分配到多张 A100，默认配置使用 3 张，对齐配置使用 4 张。各自的完整 JSONL 文件与搜索时逐字节相同。详见本地证据包中的 `additional/evidence/verification.tgz`。默认命令使用单卡，GLM 验收时保持了与单卡相同的批次分组。若要重复相同的多卡验收，可在仓库根目录执行下方示例。

```bash
out="runs/glm-repeat-$(date +%s)"
for i in 0 1 2; do
  CUDA_VISIBLE_DEVICES="$i" bash extra.sh glm chair --partition-batches --shards 3 --shard "$i" --out "$out" &
done
wait
bash extra.sh glm chair --partition-batches --shards 3 --action merge --out "$out"
cmp "$out/glm_chair_air.jsonl" additional/evidence/glm_chair_air.jsonl
```

公开仓库可以直接执行 `python tools/replay.py` 重算主指标。以下两条命令需要先恢复[本地证据包](../docs/LOCAL.md)。

```bash
bash tables.sh score
bash additional/check_focus.sh
```

第一条核对两个模型、五种方法、三项任务的 30 组预测。第二条无需 GPU 或模型，在新的 `search/focus-check.*` 目录解开 实验归档 `additional/evidence/experiments.tgz`，核对 GLM 分片、Qwen 初筛和入围记录，重评所有全量运行并对照随包交付的配置、排名、预测、表格和重复推理结果。用复现环境中的 Python 3.10、NLTK 3.9.2 和仓库词表做逐字节对照。

## 重跑参数搜索

以下示例在仓库根目录执行。更换计划文件和运行名可重跑其他组。单卡可运行任意一组完整搜索，使用 `--out` 将新预测和交付证据分开存放。跨卡示例需四张空闲卡。

```bash
if [[ -f .runtime.env ]]; then source .runtime.env; fi
export OMP_NUM_THREADS=3 HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
CUDA_VISIBLE_DEVICES=0 "${PY:-python}" -m additional.sweep qa --plan additional/focus.json --out runs/focused
CUDA_VISIBLE_DEVICES=0 "${PY:-python}" -m additional.screen_mme sa --plan additional/screen.json --out runs/screen
for i in 0 1 2 3; do
  CUDA_VISIBLE_DEVICES="$i" "${PY:-python}" -m additional.sweep gr --plan additional/refine.json \
    --shards 4 --shard "$i" --out runs/parts &
done
wait
"${PY:-python}" -m additional.merge_focus gr --plan additional/refine.json \
  --shards 4 --parts runs/parts --out runs/focused
```
