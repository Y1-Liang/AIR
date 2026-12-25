# Figure 1(b) analysis

This directory contains the code for the region-weighted Figure 1(b) analysis. The input is image `018.jpg` from [LLaVA-Bench in the Wild](https://huggingface.co/datasets/liuhaotian/llava-bench-in-the-wild/blob/main/images/018.jpg). Use the same image file for both steps. The plotting command checks its SHA-256 digest against the capture metadata.

## Environment

Run the commands in a fresh Python environment that is independent of the rest of the repository. A CUDA-capable PyTorch installation is required for measurement capture; plotting only needs the scientific Python packages.

```bash
python3.10 -m venv .venv-analysis
source .venv-analysis/bin/activate
python -m pip install torch==2.4.0 torchvision==0.19.0 --index-url https://download.pytorch.org/whl/cu121
python -m pip install transformers==4.57.3 sentencepiece numpy==2.0.2 pillow==11.3.0 matplotlib==3.9.4 pymupdf==1.26.5
```

Use a local LLaVA-1.5-7B model directory containing the processor and model files. The capture command loads that directory locally and does not fetch model files.

## Commands

Capture the visual and answer-token measurements. The parent directory of `--cache` is created when needed.

```bash
python analysis/figure_b.py capture \
    --model /path/to/llava-model \
    --image /path/to/018.jpg \
    --cache /path/to/cache/figure_b.npz
```

Plot an existing cache. The parent directory of `--output` is created when needed.

```bash
python analysis/figure_b.py plot \
    --image /path/to/018.jpg \
    --cache /path/to/cache/figure_b.npz \
    --output /path/to/figures/Figure1b_MeanAD.pdf
```

The image is checked for the expected `1588 x 1270` geometry in both commands. The `plot` command does not run a model and requires an existing cache from `capture`.

## Algorithm

`capture` uses the prompt `What are the animals in the painting and what are they doing?` with a centered, greedy reference input and 64 sampled inputs. The sampled inputs use deterministic seeds 320 through 383, temperature 0.7, and top-p 0.9. Each sampled input changes the image placement within the padded square. During a fixed-length replay of every generated answer, the code records cosine similarities between animal answer tokens and the 576 visual positions at the input of each of the 32 language-model MLP layers.

Animal aliases are grouped as bear, cat, and rabbit. Tokens within a group are averaged, and the groups present in an answer receive equal weight. The cache stores the per-position cosine array, the parsed answers and geometries, and the capture settings needed to identify the sampling layout.

`region_weights` maps the 24 x 24 visual grid back to the original image. It removes padded locations, assigns the two reference patches equal weight, and averages five local-box scales. `scores` compares every sampled cosine to the fixed reference cosine, assigns half credit to ties, and sums the comparisons with those region weights. The vertical axis is the weighted probability of beating the reference cosine, with half credit for ties. The resulting array has one entry for each sampled input, region, and layer.

`summarize` averages over sampled inputs and computes the mean absolute deviation around each layer-and-region mean. `plot` draws those means with the corresponding deviation bands using the fixed Figure 1(b) canvas geometry and writes a PDF.
