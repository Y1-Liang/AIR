# AIR 复现指南

从仓库根目录执行。运行环境为 Linux、Bash、Python 3.10、CUDA 12.4 和单张 A100 80 GB。无 GPU 时可直接运行第一节。不同批次、算子或模型版本可能导致生成差异。

## 1. 下载代码后立即核验

```bash
python tools/replay.py
python -m additional.validate_commands
```

第一条用 Python 标准库从 106,761 条计分记录复算主指标，预期显示 `36/36 passed`。其中包含逐条正确性、分组、混淆矩阵类别和幻觉物体计数，不含原始图片和问答文本。它验证计分汇总，无法替代重新推理或原文分词。第二条核对 224 条 Qwen 和 GLM 参数展开。若已有本地证据与图片包，见[本地恢复](LOCAL.md)。

## 2. 安装与数据

```bash
python3.10 -m venv .venv
source .venv/bin/activate
python -m pip install torch==2.6.0 torchvision==0.21.0 --index-url https://download.pytorch.org/whl/cu124
python -m pip install -r requirements.txt
python -m nltk.downloader -d scoring/nltk_data punkt_tab averaged_perceptron_tagger_eng wordnet
```

按[原始数据目录](DATA.md)准备所需任务。若仅运行 Qwen MME、GLM CHAIR，只准备 `chair mme`，只下载后两个模型。已恢复本地证据包和图片包时，跳过 `prepare.py` 和 NLTK 资源下载。

```bash
python tools/prepare.py chair coco aokvqa gqa mme mmbench --source raw
python download_model.py
python -m additional.weights both
bash reproduce.sh verify
bash reproduce.sh commands
CUDA_VISIBLE_DEVICES=0 bash reproduce.sh smoke
```

已有模型可设置 `MODEL` 指向 LLaVA 目录，`AIR_MODELS` 指向包含 `Qwen-VL-Chat` 和 `glm-4v-9b` 的父目录，`IMAGES` 指向图片根目录。下载需要 curl，三个模型共约 61 GB。Qwen 和 GLM 包含在推理时执行的模型代码，加载前校验文件哈希。

默认 `all` 复现使用上面的六项任务，不运行独立的 Wild 基准。需要 Wild 时，另行运行 `python tools/prepare.py wild --source raw`，再执行 `bash run.sh wild`。

## 3. 重新推理

一次完成 LLaVA 六组 AIR 和 Qwen、GLM 各十五组结果。输出目录下查看 `llava/summary.json` 和 `additional/report/tables.md`。独立复跑请换新目录，断点续跑保持同一目录和相同参数。

```bash
CUDA_VISIBLE_DEVICES=0 bash reproduce.sh run runs/paper
```

以下各行可按需单独运行。`pope` 覆盖 COCO、A-OKVQA 和 GQA，三者分别使用独立预设。

```bash
export CUDA_VISIBLE_DEVICES=0
bash run.sh chair
bash run.sh pope
bash run.sh mme
bash run.sh mmbench
bash extra.sh qwen all
bash extra.sh glm all
```

## 4. 两项重点实验

默认采用全量候选中 Hall 加认知最高的 Qwen 配置，以及 CHAIRs 加 CHAIRi 最低的 GLM 配置。以下命令显式写出参数，与 `bash extra.sh qwen mme` 和 `bash extra.sh glm chair` 等价。

```bash
CUDA_VISIBLE_DEVICES=0 bash extra.sh qwen mme --layers 12 22 --ratio 0.28 --threshold 0.75 --rule multiply --enhance 1.09 --suppress 0.96 --batch 32 --vision-batch 6 --cap 1 --dtype bfloat16 --template raw
CUDA_VISIBLE_DEVICES=0 bash extra.sh glm chair --layers 5 20 --ratio 0.24 --threshold 0.8 --rule multiply --enhance 1.14 --suppress 0.95 --batch 12 --vision-batch 2 --cap 64 --dtype float16 --prompt 'Please describe this image in detail.'
```

|任务|论文|默认配置|按论文误差选参|
|---|---:|---:|---:|
|Qwen MME Hall / 认知 ↑|636.7 / 352.1|626.67 / 370.36|621.67 / 351.79|
|GLM CHAIRs / CHAIRi ↓|11.6 / 5.3|11.00 / 4.97|11.60 / 5.26|

```bash
bash extra.sh qwen mme --candidate t_sg_4
bash extra.sh glm chair --candidate t_gt_3
```

以上两条是误差最小的对照。论文精度下 GLM 对照为 11.6 / 5.3。默认结果与对照均为按完整任务统一配置的实测结果。使用了已知基准得分选参，不能据此推出泛化收益。详见[搜索和复跑记录](../additional/FOCUS.md)、[LLaVA 参数表](LLAVA.md)与[五种方法对照](../additional/evidence/tables.md)。
