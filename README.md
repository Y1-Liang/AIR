# AIR

**[Look Carefully: Adaptive Visual Reinforcements in Multimodal Large Language Models for Hallucination Mitigation](https://proceedings.iclr.cc/paper_files/paper/2026/file/83749a89d03df30c66af88020e4c7892-Paper-Conference.pdf)**

ICLR 2026 · [Proceedings](https://proceedings.iclr.cc/paper_files/paper/2026/hash/83749a89d03df30c66af88020e4c7892-Abstract-Conference.html) · [中文复现指南](docs/REPRODUCE.md)

This is the official implementation of AIR. AIR uses the model's decoding uncertainty to decide when to reinforce visual information. It works at inference time with LLaVA-1.5-7B, Qwen-VL-Chat and GLM-4V-9B.

[Tables 1, 2, 3 and 5](results/AIR-Main.pdf) · [Tables 8, 9 and 10](results/AIR-Appendix.pdf) · [All appendix methods (CSV)](results/appendix.csv) · [Data layout](docs/DATA.md) · [Evaluation protocol](METHODS.md)

## Quick start

We ran the experiments on Linux with Python 3.10, PyTorch 2.6, CUDA 12.4 and A100 80 GB GPUs. The commands below run sequentially on one GPU. Use a new output directory when changing a preset.

```bash
git clone https://github.com/Y1-Liang/AIR.git
cd AIR
python3.10 -m venv .venv
source .venv/bin/activate
python -m pip install torch==2.6.0 torchvision==0.21.0 --index-url https://download.pytorch.org/whl/cu124
python -m pip install -r requirements.txt
python -m nltk.downloader -d scoring/nltk_data punkt_tab averaged_perceptron_tagger_eng wordnet
```

### Set the paths once

Use the [benchmark layout](docs/DATA.md) for either the original files or an already prepared dataset. `--model` points directly to the LLaVA-HF checkpoint. `--air-models` points to a directory containing `Qwen-VL-Chat/` and `glm-4v-9b/`. The model files must match the [LLaVA](configs/model.json), [Qwen](additional/Qwen-VL-Chat.json) and [GLM](additional/glm-4v-9b.json) manifests.

```bash
python tools/setup_paths.py \
  --source /path/to/benchmarks \
  --model /path/to/llava-1.5-7b-hf \
  --air-models /path/to/models

export CUDA_VISIBLE_DEVICES=0
bash reproduce.sh verify
bash reproduce.sh smoke
```

The setup command checks the selected data, prepares annotations and writes local paths to the ignored `.runtime.env` file. The shell scripts read it automatically. `verify` checks image and weight hashes. `smoke` generates two answers per task. No source edits are needed. Model code is loaded from local checkpoints. Review it before use.

### Reproduce the results

```bash
bash reproduce.sh all runs/paper
python tools/appendix_csv.py --input runs/paper/appendix/appendix.json --output runs/paper/appendix/comparison.csv
```

This command writes [main metrics](results/main.json) to `runs/paper/main/main.json` and [appendix metrics](results/appendix.json) to `runs/paper/appendix/appendix.json`. The same 26–32 predictions feed Tables 1 and 5. Table 10 reads the AIR answers generated for Table 3. Each appendix table also runs the comparison methods shown in that table.

| Scope | Command |
|---|---|
| Tables 1, 2, 3 and 5, AIR only | `bash reproduce.sh main runs/core` |
| Table 8, 32-token CHAIR | `bash reproduce.sh table8 runs/t8` |
| Table 9, Qwen POPE | `bash reproduce.sh table9 runs/t9` |
| Table 10, MME | `bash reproduce.sh table10 runs/t10` |
| Tables 8–10 together | `bash reproduce.sh appendix runs/appendix` |
| Print effective inference arguments | `bash reproduce.sh commands` |
| Check bundled scoring records without a GPU | `bash reproduce.sh check` |

To run a single benchmark, choose its model and task. These commands use the same presets as the table scripts.

```bash
bash run.sh pope --out runs/llava-pope
bash extra.sh qwen mme --out runs/qwen-mme
bash extra.sh qwen pope --out runs/qwen-pope
bash extra.sh glm chair --out runs/glm-chair
```

For a Qwen MME-only installation, supply `--tasks mme --air-models /path/to/models` to the setup command. Only the MME data and Qwen checkpoint are needed for that run. To run just the AIR rows of the appendix, use `python appendix.py appendix --air-only --out runs/air-appendix` in the activated environment.

## Implementation and evaluation

We retain the 100 original visual tokens farthest from their mean, compare 12 crops to those tokens using Sinkhorn optimal transport, and concatenate every qualifying crop. An entropy gate selects the decoding step and layer for injection. See [visual selection](air_utils.py), [LLaVA decoding](generate.py) and [Qwen and GLM decoding](additional/backend.py).

The paper specifies an OT cutoff of 0.06. The [LLaVA](configs/best.json) and [Qwen and GLM](additional/presets.json) presets include task-specific cutoffs evaluated on the reported benchmarks. Pass `--ot-tau 0.06` to either single-benchmark command to use the paper cutoff. Treat these numbers as benchmark reproductions. See [evaluation details](METHODS.md) for the BLEU approximation, baseline implementations and MMBench label versions.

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
