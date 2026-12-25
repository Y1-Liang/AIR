# Figure 1(b) analysis

This directory contains the code for the region-weighted Figure 1(b) analysis. The input is image `018.jpg` from [LLaVA-Bench in the Wild](https://huggingface.co/datasets/liuhaotian/llava-bench-in-the-wild/blob/main/images/018.jpg). Use the same image file for both steps. The plotting command checks its SHA-256 digest against the capture metadata.

## Plot the bundled measurements

Run from the repository root with Python 3.10. The [image](data/painting.jpeg) and [measurement cache](data/figure_b.npz) are included. No GPU or model download is needed for this step.

```bash
python3.10 -m venv .venv-analysis
source .venv-analysis/bin/activate
python -m pip install numpy==2.0.2 pillow==11.3.0 matplotlib==3.9.4 pymupdf==1.26.5
python analysis/figure_b.py plot \
    --image analysis/data/painting.jpeg \
    --cache analysis/data/figure_b.npz \
    --output runs/analysis/Figure1b_MeanAD.pdf
```

## Capture new measurements

Use the same environment on a CUDA machine. Set the model path to a local LLaVA-1.5-7B checkpoint with its processor. Write new measurements under `runs/` to preserve the bundled files.

```bash
python -m pip install torch==2.4.0 torchvision==0.19.0 --index-url https://download.pytorch.org/whl/cu121
python -m pip install transformers==4.57.3 sentencepiece
python analysis/figure_b.py capture \
    --model /path/to/llava-model \
    --image analysis/data/painting.jpeg \
    --cache runs/analysis/figure_b.npz
python analysis/figure_b.py plot \
    --image analysis/data/painting.jpeg \
    --cache runs/analysis/figure_b.npz \
    --output runs/analysis/new_capture.pdf
```

## Algorithm

`capture` uses the prompt `What are the animals in the painting and what are they doing?` with a centered, greedy reference input and 64 sampled inputs. The sampled inputs use deterministic seeds 320 through 383, temperature 0.7, and top-p 0.9. Each sampled input changes the image placement within the padded square. During a fixed-length replay of every generated answer, the code records cosine similarities between animal answer tokens and the 576 visual positions at the input of each of the 32 language-model MLP layers.

Animal aliases are grouped as bear, cat, and rabbit. Tokens within a group are averaged, and the groups present in an answer receive equal weight. The cache stores the per-position cosine array, the parsed answers and geometries, and the capture settings needed to identify the sampling layout.

`region_weights` maps the 24 x 24 visual grid back to the original image. It removes padded locations, assigns the two reference patches equal weight, and averages five local-box scales. `scores` compares every sampled cosine to the fixed reference cosine, assigns half credit to ties, and sums the comparisons with those region weights. The vertical axis is the weighted probability of beating the reference cosine, with half credit for ties. The resulting array has one entry for each sampled input, region, and layer.

`summarize` averages over sampled inputs and computes the mean absolute deviation around each layer-and-region mean. `plot` draws those means with the corresponding deviation bands using the fixed Figure 1(b) canvas geometry and writes a PDF.
