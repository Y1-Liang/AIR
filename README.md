<div align="center">

# AIR · Look Carefully

**Adaptive Visual Reinforcements in Multimodal Large Language Models for Hallucination Mitigation**

**ICLR 2026**

Xingyu Zhu · Kesen Zhao · Liang Yi · Shuo Wang · Zhicai Wang · Beier Zhu · Hanwang Zhang · Xiangnan He

[Paper](https://proceedings.iclr.cc/paper_files/paper/2026/file/83749a89d03df30c66af88020e4c7892-Paper-Conference.pdf) · [ICLR Proceedings](https://proceedings.iclr.cc/paper_files/paper/2026/hash/83749a89d03df30c66af88020e4c7892-Abstract-Conference.html) · [Quick start](#quick-start) · [Results](#results) · [Citation](#citation) · [中文指南](docs/REPRODUCE.md)

</div>

This is the official code repository for [*Look Carefully*](https://proceedings.iclr.cc/paper_files/paper/2026/hash/83749a89d03df30c66af88020e4c7892-Abstract-Conference.html). **AIR** (Adaptive Visual Reinforcement) helps multimodal language models ground their answers in image regions relevant to the current decoding step. It works at inference time without retraining the model.

## How AIR works

1. **Reduce visual redundancy.** AIR represents the full image and each local crop with a compact set of visual tokens selected by similarity to a prototype.
2. **Select a region.** When the decoder is uncertain, AIR uses optimal transport to compare its hidden states with the candidate patches.
3. **Reinforce the prediction.** AIR mixes visual information from the best-aligned patch into the next feed-forward layer. The selected region can change as the answer unfolds.

See [visual token selection](air_utils.py), [LLaVA decoding](generate.py) and [Qwen-VL and GLM-4V integration](additional/backend.py).

## Quick start

The experiments used Linux, Bash, Python 3.10, CUDA 12.4 and one A100 80 GB. The checkpoint download scripts require curl.

```bash
git clone https://github.com/Y1-Liang/AIR.git
cd AIR
python3.10 -m venv .venv
source .venv/bin/activate
python -m pip install torch==2.6.0 torchvision==0.21.0 --index-url https://download.pytorch.org/whl/cu124
python -m pip install -r requirements.txt
python -m nltk.downloader -d scoring/nltk_data punkt_tab averaged_perceptron_tagger_eng wordnet
```

### Run LLaVA-1.5 on CHAIR

Start with the COCO 2014 validation images and annotations listed in the [data guide](docs/DATA.md). For this example, only the CHAIR inputs and LLaVA checkpoint are needed.

```bash
python tools/prepare.py chair --source raw
python download_model.py
bash run.sh chair --action verify
CUDA_VISIBLE_DEVICES=0 bash run.sh chair --out runs/llava-chair
```

Read the scores in `runs/llava-chair/summary.json`. The [LLaVA configuration](configs/best.json) sets the layer bounds, entropy threshold, mixing ratio and decoding options for each task. On CHAIR, bounds `26 31` enable gating at layers 27 through 30 with zero-based indexing. See [layer conventions](METHODS.md).

### Evaluate all three models

Arrange the remaining [benchmark files](docs/DATA.md) under `raw/`. The three checkpoints require about 61 GB in total. Review the model code distributed with Qwen and GLM before loading their checkpoints.

```bash
python tools/prepare.py chair coco aokvqa gqa mme mmbench --source raw
python download_model.py
python -m additional.weights both
bash reproduce.sh verify
CUDA_VISIBLE_DEVICES=0 bash reproduce.sh smoke
CUDA_VISIBLE_DEVICES=0 bash reproduce.sh run runs/paper
```

The full run executes six LLaVA evaluations and fifteen evaluations each for Qwen and GLM, including comparison methods. Results are written to `runs/paper/llava/summary.json` and `runs/paper/additional/report/tables.md`. Reuse an output directory to resume a matching run, or choose a new one for a fresh evaluation.

### Run individual benchmarks

Each command loads the corresponding [LLaVA](configs/best.json) or [Qwen and GLM](additional/presets.json) preset.

```bash
export CUDA_VISIBLE_DEVICES=0
bash run.sh pope           # COCO, A-OKVQA and GQA
bash run.sh mme
bash run.sh mmbench
bash extra.sh qwen mme
bash extra.sh glm chair
```

Run `bash reproduce.sh commands` to inspect the expanded arguments. See the [LLaVA guide](docs/LLAVA.md), [additional model guide](additional/README.md) and [alternative configurations](additional/FOCUS.md) for individual settings and baseline commands.

## Results

Each cell shows **paper → measured with the released presets**. Lower CHAIR scores indicate fewer hallucinations. Higher MME and MMBench scores indicate better performance.

| Model | CHAIRs ↓ | CHAIRi ↓ | MME Hall ↑ | MME cognition ↑ | MMBench ↑ |
|---|---:|---:|---:|---:|---:|
| LLaVA-1.5-7B | 18.4 → 18.40 | 5.7 → 5.73 | 638.3 → 633.33 | 372.5 → 372.50 | 64.7 → 64.46 |
| Qwen-VL-Chat | 18.6 → 18.80 | 5.9 → 5.87 | 636.7 → 626.67 | 352.1 → 370.36 | 60.0 → 59.02 |
| GLM-4V-9B | 11.6 → 11.00 | 5.3 → 4.97 | 703.3 → 703.33 | 479.6 → 482.14 | 81.3 → 81.36 |

LLaVA POPE macro accuracy / F1 across all nine splits is **84.91 / 85.10** on 27,000 questions. The paper reports 84.97 / 85.17. See [all nine splits](docs/LLAVA.md).

CHAIR uses 500 images and MME uses 2,374 questions. MMBench uses 4,377 prompts with circular evaluation over 1,176 groups for LLaVA and 1,164 groups for Qwen and GLM. See the [MMBench version notes](additional/mmbench_audit/release1164/README.md) and [baseline comparisons](additional/evidence/tables.md).

**Preset selection.** The released configurations were calibrated on benchmark results. Qwen MME maximizes the sum of Hall and cognition scores, and GLM CHAIR minimizes the sum of CHAIRs and CHAIRi. Other presets target the paper values. These runs do not establish gains on held-out data. The [LLaVA search](evidence/ranking.csv) and [Qwen and GLM search](additional/evidence/ranking.csv) record the evaluated candidates.

### Check scores without a GPU

With Python 3.10 or later, the following command checks 36 evaluation summaries against the included per-example scoring records and validates 224 command expansions. It uses only the Python standard library and Bash. It does not regenerate predictions or rescore raw captions.

```bash
bash reproduce.sh check
```

## Citation

If you use AIR in your research, please cite our paper.

```bibtex
@inproceedings{zhu2026lookcarefully,
  title     = {Look Carefully: Adaptive Visual Reinforcements in Multimodal Large Language Models for Hallucination Mitigation},
  author    = {Zhu, Xingyu and Zhao, Kesen and Yi, Liang and Wang, Shuo and
               Wang, Zhicai and Zhu, Beier and Zhang, Hanwang and He, Xiangnan},
  booktitle = {International Conference on Learning Representations},
  year      = {2026},
  url       = {https://proceedings.iclr.cc/paper_files/paper/2026/hash/83749a89d03df30c66af88020e4c7892-Abstract-Conference.html}
}
```

## License and acknowledgments

The code is distributed under the [Apache License 2.0](LICENSE). We thank the developers of LLaVA, Qwen-VL, GLM-4V, MemVR, VCD and the evaluation benchmarks. Model weights and datasets remain subject to their respective terms. See [NOTICE](NOTICE) for attribution.
