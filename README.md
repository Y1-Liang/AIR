# AIR

Official implementation of [Look Carefully: Adaptive Visual Reinforcements in Multimodal Large Language Models for Hallucination Mitigation](https://proceedings.iclr.cc/paper_files/paper/2026/hash/83749a89d03df30c66af88020e4c7892-Abstract-Conference.html) (ICLR 2026).

AIR selects visual features and reinjects them during decoding. This repository includes inference code for LLaVA-1.5, Qwen-VL-Chat and GLM-4V-9B, benchmark preparation tools and evaluation commands.

## Quick start

The evaluation environment uses Linux with Python 3.10, PyTorch 2.6, CUDA 12.4 and A100 80 GB GPUs. The commands below run sequentially on one GPU. Use a new output directory when changing a preset.

```bash
git clone https://github.com/Y1-Liang/AIR.git
cd AIR
python3.10 -m venv .venv
source .venv/bin/activate
python -m pip install torch==2.6.0 torchvision==0.21.0 --index-url https://download.pytorch.org/whl/cu124
python -m pip install -r requirements.txt
python -m nltk.downloader -d scoring/nltk_data punkt_tab averaged_perceptron_tagger_eng wordnet
```

### Configure local paths

Use the [benchmark layout](docs/DATA.md) for either the original files or an already prepared dataset. `--model` points directly to the LLaVA-HF checkpoint. `--air-models` points to a directory containing `Qwen-VL-Chat/` and `glm-4v-9b/`. The model files must match the [LLaVA](configs/model.json), [Qwen](additional/Qwen-VL-Chat.json) and [GLM](additional/glm-4v-9b.json) manifests.

```bash
python tools/setup_paths.py \
  --source /path/to/benchmarks \
  --model /path/to/llava-1.5-7b-hf \
  --air-models /path/to/models

export CUDA_VISIBLE_DEVICES=0
bash evaluate.sh verify
bash evaluate.sh smoke
```

The setup command checks the selected data, prepares annotations and writes local paths to the ignored `.runtime.env` file. The shell scripts read it automatically. `verify` checks image and weight hashes. `smoke` generates two answers per task. No source edits are needed. Model code is loaded from local checkpoints. Review it before use.

### Run the benchmarks

```bash
bash evaluate.sh all runs/paper
```

This runs Tables 1, 2, 3, 5 and 8–10. The main and appendix evaluators write metrics under `runs/paper/main/` and `runs/paper/appendix/`. Tables 1 and 5 share the 26–32 captions. Tables 3 and 10 share the MME predictions. See the [extended benchmark guide](docs/EXTENDED.md) for Tables 11–21.

| Scope | Command |
|---|---|
| Tables 1, 2, 3 and 5, AIR only | `bash evaluate.sh main runs/core` |
| LLaVA-1.5-7B, 64-token CHAIR | `bash run.sh chair --out runs/llava-chair` |
| Table 5 and the shared LLaVA CHAIR run | `python main_eval.py --chair-only --out runs/paper/main` |
| Tables 4, 12, 14–16 and the externally judged parts of Table 20 | [Generate paired answers](#paired-answers-for-luna-evaluation) |
| Table 6, [CHAIR component ablations](docs/EXTENDED.md#table-6) | `bash evaluate.sh table6 runs/t6` |
| Table 8, 32-token CHAIR | `bash evaluate.sh table8 runs/t8` |
| LLaVA-1.5-7B, 32-token CHAIR with the alternative OT preset | `bash run.sh chair --preset configs/llava_chair32_ot.json --out runs/t8-ot` |
| Table 9, Qwen POPE | `bash evaluate.sh table9 runs/t9` |
| Table 10, MME | `bash evaluate.sh table10 runs/t10` |
| Tables 8–10 together | `bash evaluate.sh appendix runs/appendix` |
| Table 18, P9 and matched random crops | `bash extended/run.sh 18 extended_data runs/extended` |
| Table 21, average and noise controls | [Run CHAIR controls](docs/EXTENDED.md#chair-controls-and-generation-lengths) |
| Table 20, SENTINEL | [Run generation and AMBER scoring](docs/EXTENDED.md#table-20) |
| Print effective inference arguments | `bash evaluate.sh commands` |
| Validate model options without a GPU | `bash evaluate.sh check` |

For a CHAIR-only setup, run `python tools/setup_paths.py --tasks chair --source /path/to/benchmarks --model /path/to/llava-1.5-7b-hf`.

To run a single benchmark, choose its model and task. These commands use the same presets as the table scripts.

```bash
bash run.sh pope --out runs/llava-pope
bash extra.sh qwen mme --out runs/qwen-mme
bash extra.sh qwen pope --out runs/qwen-pope
bash extra.sh glm chair --out runs/glm-chair
```

For a Qwen MME-only installation, supply `--tasks mme --air-models /path/to/models` to the setup command. Only the MME data and Qwen checkpoint are needed for that run. To run just the AIR rows of the appendix, use `python appendix.py appendix --air-only --out runs/air-appendix` in the activated environment.


### Paired answers for Luna evaluation

We used GPT-6 Luna in a separate evaluation of LLaVA-Bench in the Wild, HallusionBench, MMHal-Bench, MM-Vet and Object HalBench. The paper used different judges. The scripts here generate model answers locally and never call a judge or upload data.

After [preparing the extended datasets](docs/EXTENDED.md#prepare-the-extended-data), run one table or all six. The full command needs both LLaVA checkpoints, Qwen-VL-Chat, GLM-4V-9B and the two SENTINEL adapters.

```bash
bash extended/answers.sh 4 extended_data runs/answers
export MODEL13=/path/to/llava-1.5-13b-hf
bash extended/answers.sh all extended_data runs/answers
```

See the [per-table commands and output files](docs/EXTENDED.md#paired-answers-for-luna-evaluation) for the corresponding model pairs and judging protocols.

## Figure 1(b)

Use the [visual token analysis guide](analysis/README.md) to capture activations with LLaVA-1.5-7B and plot layer-wise similarity. This analysis uses a separate environment. The [image](analysis/data/painting.jpeg) and [measurement cache](analysis/data/figure_b.npz) are included. Plotting requires no checkpoint or GPU.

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
