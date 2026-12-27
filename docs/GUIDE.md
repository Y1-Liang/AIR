# AIR 评测指南

[数据准备](DATA.md) · [评测方法](../METHODS.md) · [扩展实验](EXTENDED.md) · [图 1(b) 分析](../analysis/README.md)

## 1. 安装环境

在 Linux 下从仓库根目录执行。测试环境为 Python 3.10、PyTorch 2.6、CUDA 12.4 和 A100 80 GB。单卡可顺序执行。

```bash
python3.10 -m venv .venv
source .venv/bin/activate
python -m pip install torch==2.6.0 torchvision==0.21.0 --index-url https://download.pytorch.org/whl/cu124
python -m pip install -r requirements.txt
python -m nltk.downloader -d scoring/nltk_data punkt_tab averaged_perceptron_tagger_eng wordnet
```

## 2. 配置本地路径

`--source` 指向按[数据指南](DATA.md)摆放的原始数据根目录，也可以指向已有的预处理目录。`--model` 直接指向 LLaVA 的 Hugging Face 权重目录。`--air-models` 指向包含 `Qwen-VL-Chat/` 和 `glm-4v-9b/` 的上级目录。脚本会生成不提交到 Git 的 `.runtime.env`，之后无需编辑源码。

```bash
python tools/setup_paths.py \
  --source /path/to/benchmarks \
  --model /path/to/llava-1.5-7b-hf \
  --air-models /path/to/models
export CUDA_VISIBLE_DEVICES=0
bash evaluate.sh verify
bash evaluate.sh smoke
```

只做 Qwen MME 时，数据目录只需准备 MME，模型目录只需包含 `Qwen-VL-Chat/`。以下命令可从刚安装好的环境直接开始。若明确要更换已保存的路径，在配置命令末尾加 `--force`。

```bash
python tools/setup_paths.py --source /path/to/benchmarks --tasks mme --air-models /path/to/models
bash extra.sh qwen mme --action verify
bash extra.sh qwen mme --out runs/qwen-mme
```

## 3. 生成表格数据

```bash
bash evaluate.sh all runs/paper
```

主实验写入 `runs/paper/main/main.json`，附录写入 `runs/paper/appendix/appendix.json`。同一次运行中，表 1 与表 5 的 26–32 行使用同一份描述，表 3 与表 10 共用三份 MME 预测。可选以下命令单独运行各表。

```bash
bash evaluate.sh main runs/core
bash evaluate.sh table6 runs/t6
bash evaluate.sh table8 runs/t8
bash evaluate.sh table9 runs/t9
bash evaluate.sh table10 runs/t10
bash evaluate.sh appendix runs/appendix
```

附录默认计算表内全部方法。只跑 AIR 时执行 `python appendix.py appendix --air-only --out runs/air-appendix`。表 8 是 LLaVA 和 Qwen 的 32-token CHAIR，表 9 是 Qwen 的 27,000 道 POPE 题，表 10 给出三模型的 MME 总分、感知与认知。单列 BLEU 按区分大小写的空白分词计算 BLEU-1 至 BLEU-4 的平均值，作为论文指标的近似值。`visaug` 是 VAF 的本地近似实现。

## 4. 复核和调整

```bash
bash evaluate.sh check
bash evaluate.sh commands
python main_eval.py --out runs/paper/main --audit-only
python appendix.py appendix --main-dir runs/paper/main --out runs/paper/appendix --action score
```

前两条不需要 GPU。其余命令使用第 3 节的完整输出。未改变配置时可以复用输出目录断点续跑。切换参数请使用新目录。

三个模型都采用 12 个裁块和距离原型最远的 100 个原图 token。`--ot-tau` 控制裁块通过条件，`--threshold` 控制解码门控。命令不传参数时自动使用对应任务的发布配置。要检查论文固定阈值，可运行 `bash extra.sh qwen mme --ot-tau 0.06 --out runs/qwen-fixed`。

## 5. CHAIR 对照与 SENTINEL

表 6 使用同一份图像清单、提示词和 64-token 生成配置。单独执行 `bash evaluate.sh table6 runs/t6` 后，四个子目录依次为 `full`（保留全部原图 token，关闭 OT）、`ot_only`（只启用 OT）、`reduced_only`（只启用原型筛选）和 `air`（两项都启用）。每个目录中的 `chair_air.metrics.json` 保存该条件的指标。各组都保留 AIR 的注意力调整和注入门控。

表 8 的默认命令保持不变。要单独运行 LLaVA 的另一组 32-token 配置，请执行 `bash run.sh chair --preset configs/llava_chair32_ot.json --out runs/t8-ot`。两组使用相同图像和提示词。完整计分命令见[扩展评测指南](EXTENDED.md#chair-controls-and-generation-lengths)。

下面的命令从仓库根目录执行。LLaVA 的 64-token CHAIR、随机裁块、均值和噪声对照共用 `configs/llava.json` 中的 `chair` 配置。表 8 单独使用 `configs/llava_chair32.json`。

```bash
python main_eval.py --chair-only --out runs/paper/main
python main_eval.py --chair-only --audit-only --out runs/paper/main
bash extended/run.sh 18 extended_data runs/extended
bash extended/run.sh 21 extended_data runs/extended
python -m extended.score --out runs/extended --main runs/paper/main
```

表 20 需要本地的 LLaVA-1.5 基座、同尺寸的 SENTINEL 适配器和准备好的数据。按[扩展评测指南](EXTENDED.md#table-20)配置评分环境，设置 `MODEL13` 和 `AMBER_REPO`，再运行以下命令。最后一条以 13B 的 AIR 输出为例。

```bash
export MODEL13=/path/to/llava-1.5-13b-hf
export AMBER_REPO=/path/to/AMBER
bash extended/run.sh 20 extended_data runs/extended
.venv-amber/bin/python extended/amber.py score-amber --mode official \
  --repo "$AMBER_REPO" --root extended_data/amber \
  --pred runs/extended/t20/13B_sentinel_amber/amber_air.jsonl \
  --output runs/extended/t20/13B_sentinel_amber/amber_air.official.json
```

AMBER 的官方模式直接调用上游 `inference.py`。Object HalBench 的本地词表匹配和 HallusionBench 的本地二分类解析仅用于离线检查。
