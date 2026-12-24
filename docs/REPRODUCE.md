# AIR 复现指南

[主实验对照表](../results/AIR-Main.pdf) · [附录对照表](../results/AIR-Appendix.pdf) · [附录全部方法与论文逐项对照](../results/appendix.csv) · [数据目录与来源](DATA.md) · [评测口径](../METHODS.md)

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
bash reproduce.sh verify
bash reproduce.sh smoke
```

只做 Qwen MME 时，数据目录只需准备 MME，模型目录只需包含 `Qwen-VL-Chat/`。以下命令可从刚安装好的环境直接开始。若明确要更换已保存的路径，在配置命令末尾加 `--force`。

```bash
python tools/setup_paths.py --source /path/to/benchmarks --tasks mme --air-models /path/to/models
bash extra.sh qwen mme --action verify
bash extra.sh qwen mme --out runs/qwen-mme
```

## 3. 生成表格数据

```bash
bash reproduce.sh all runs/paper
```

主实验写入 `runs/paper/main/main.json`，附录写入 `runs/paper/appendix/appendix.json`。同一次运行中，表 1 与表 5 的 26–32 行使用同一份描述，表 3 与表 10 共用三份 MME 预测。可选以下命令单独运行各表。

```bash
bash reproduce.sh main runs/core
bash reproduce.sh table8 runs/t8
bash reproduce.sh table9 runs/t9
bash reproduce.sh table10 runs/t10
bash reproduce.sh appendix runs/appendix
```

附录默认计算表内全部方法。只跑 AIR 时执行 `python appendix.py appendix --air-only --out runs/air-appendix`。表 8 是 LLaVA 和 Qwen 的 32-token CHAIR，表 9 是 Qwen 的 27,000 道 POPE 题，表 10 给出三模型的 MME 总分、感知与认知。单列 BLEU 按区分大小写的空白分词计算 BLEU-1 至 BLEU-4 的平均值，作为论文指标的近似值。`visaug` 是 VAF 的本地近似实现。

## 4. 复核和调整

```bash
bash reproduce.sh check
bash reproduce.sh commands
python aligned.py --out runs/paper/main --audit-only
python appendix.py appendix --main-dir runs/paper/main --out runs/paper/appendix --action score
python tools/appendix_csv.py --input runs/paper/appendix/appendix.json --output runs/paper/appendix/comparison.csv
python tools/appendix_pdf.py --input runs/paper/appendix/appendix.json --output runs/paper/appendix/report.tex
pdflatex -halt-on-error -output-directory runs/paper/appendix runs/paper/appendix/report.tex
```

前两条不需要 GPU。其余命令使用第 3 节的完整输出，其中 PDF 排版需要 TeX Live。未改变配置时可以复用输出目录断点续跑。切换参数请使用新目录。

三个模型都采用 12 个裁块和距离原型最远的 100 个原图 token。`--ot-tau` 控制裁块通过条件，`--threshold` 控制解码门控。命令不传参数时自动使用对应任务的发布配置。要检查论文固定阈值，可运行 `bash extra.sh qwen mme --ot-tau 0.06 --out runs/qwen-fixed`。部分发布参数根据同一批评测结果调整，结果不能作为未见数据上的独立验证。
