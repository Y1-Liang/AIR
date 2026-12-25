# Figure 1(b) · Visual token analysis

Run the following commands from the repository root. Plotting uses only the [bundled NPZ](data/figure_b.npz). A CUDA GPU and a local LLaVA-1.5-7B Hugging Face checkpoint are needed only to generate new measurements.

## Plot the bundled measurements

```bash
python3.10 -m venv .venv-analysis
source .venv-analysis/bin/activate
python -m pip install -r analysis/requirements.txt
python analysis/figure_b.py --out runs/figure1b
```

The plotting script writes [Figure1b.pdf](data/Figure1b.pdf) in the specified directory. Running `python analysis/figure_b.py` without arguments writes the PDF under `analysis/`.

## Generate an NPZ from the image

Use a separate Linux environment for GPU inference. The [input image](data/painting.jpeg) corresponds to image 018 in [LLaVA-Bench in the Wild](https://huggingface.co/datasets/liuhaotian/llava-bench-in-the-wild). Supply the local model directory containing weights, tokenizer and processor.

```bash
python3.10 -m venv .venv-capture
source .venv-capture/bin/activate
python -m pip install torch==2.4.0 torchvision==0.19.0 --index-url https://download.pytorch.org/whl/cu121
python -m pip install -r analysis/requirements-gpu.txt
CUDA_VISIBLE_DEVICES=0 python analysis/generate_npz.py \
  --model /path/to/llava-1.5-7b-hf \
  --output runs/figure1b/fresh.npz
```

The example keeps the bundled cache intact. Omitting `--output` replaces `analysis/data/figure_b.npz`. Switch back to the plotting environment to use your new cache.

```bash
source .venv-analysis/bin/activate
python analysis/figure_b.py --npz runs/figure1b/fresh.npz --out runs/figure1b/fresh
```

## Method

The first observation uses greedy decoding on a centered image. The following 64 observations vary the padded image placement and sample answers with seeds 320–383. The archive contains the image dimensions, generation configuration, answers, token positions and a cosine array of shape `(65, 32, 576)`. Each answer is replayed to measure the alignment of animal tokens at each MLP input with the projected visual tokens.

The vertical axis is a weighted win rate. Each cosine is compared with a reference distribution that gives equal weight to the first two foreground regions. Ties count as half a win. Local regions average five box scales. Each curve shows the mean across the 64 samples, with a band of one mean absolute deviation computed independently for each region and layer. Sampling can vary across software versions and hardware.
