"""Capture and plot the region-weighted analysis for Figure 1(b)."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
from io import BytesIO
from pathlib import Path

import numpy as np


IMAGE_SIZE = (1588, 1270)
QUESTION = "What are the animals in the painting and what are they doing?"
LABELS = ("Patch 1", "Patch 2", "Original Image", "Patch 3")
COLORS = ("#ff7878", "#005aa3", "#3cba54", "#ffa600")
BOXES = (
    (695, 71, 1588, 800),
    (10, 11, 804, 721),
    (0, 0, 1588, 1270),
    (469, 485, 1211, 1218),
)
SCALES = (0.5, 0.5625, 0.625, 0.6875, 0.75)
SEEDS = (-1, *range(320, 384))


def load_image(path: Path):
    """Load the expected LLaVA-Bench image and check its geometry."""
    from PIL import Image

    with Image.open(path) as source:
        if source.size != IMAGE_SIZE:
            raise ValueError(
                f"expected an image of size {IMAGE_SIZE[0]}x{IMAGE_SIZE[1]}, "
                f"got {source.size[0]}x{source.size[1]}"
            )
        return source.convert("RGB")


def region_weights(geometry: np.ndarray) -> np.ndarray:
    """Map every visual grid location to the original image regions."""
    side, left, top = geometry.T[:, :, None]
    row, col = (np.indices((24, 24)).reshape(2, -1) + 0.5) / 24
    x, y = side * col - left, side * row - top
    valid = (x >= 0) & (x < IMAGE_SIZE[0]) & (y >= 0) & (y < IMAGE_SIZE[1])
    weights = []
    for scale in SCALES:
        masks = []
        for index, (x0, y0, x1, y1) in enumerate(BOXES):
            dx, dy = (x1 - x0) * (1 - scale) / 2, (y1 - y0) * (1 - scale) / 2
            inside = (x >= x0 + dx) & (x < x1 - dx) & (y >= y0 + dy) & (y < y1 - dy)
            masks.append(valid if index == 2 else valid & inside)
        mask = np.stack(masks, axis=1)
        weights.append(mask / mask.sum(axis=2, keepdims=True))
    return np.mean(weights, axis=0)


def scores(db) -> np.ndarray:
    """Return the 64 samples by 4 regions by 32 layers win-rate array."""
    answers = json.loads(str(db["answers"]))
    animal = db["animal"]
    if animal.shape != (65, 32, 576) or not np.isfinite(animal).all():
        raise ValueError("the cache must contain 65 complete 32-layer cosine measurements")
    if [answer["seed"] for answer in answers] != list(SEEDS):
        raise ValueError("the cache has an unexpected reference or sampling order")

    weights = region_weights(np.array([answer["geometry"] for answer in answers]))
    # Patch 1 and Patch 2 each receive half of the fixed reference measurement.
    foreground = weights[0, :2].mean(axis=0)
    result = []
    for layer in animal.swapaxes(0, 1):
        reference, draws = layer[0], layer[1:]
        order = reference.argsort(kind="stable")
        reference = reference[order]
        cumulative = np.r_[0.0, foreground[order].cumsum()]
        # Averaging the left and right cumulative weights gives ties half credit.
        lower = cumulative[reference.searchsorted(draws, "left")]
        upper = cumulative[reference.searchsorted(draws, "right")]
        wins = (lower + upper) / (2 * cumulative[-1])
        result.append(np.einsum("nrp,np->nr", weights[1:], wins))
    return np.stack(result, axis=-1)


def summarize(samples: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Average over the 64 samples and compute the mean absolute deviation."""
    mean = samples.mean(axis=0)
    halfwidth = np.abs(samples - mean).mean(axis=0)
    return mean, halfwidth


def plot(means: np.ndarray, halfwidth: np.ndarray, path: Path) -> None:
    """Draw the four layer curves and save the compact PDF figure."""
    import fitz
    from matplotlib import rcParams
    from matplotlib.figure import Figure

    path.parent.mkdir(parents=True, exist_ok=True)
    rcParams.update(
        {"pdf.fonttype": 42, "font.family": "DejaVu Sans", "path.simplify": False}
    )
    # Keep the original canvas and axes geometry, in points.
    width, height = 490, 177
    figure = Figure(figsize=(width / 0.68448 / 72, height / 0.64 / 72), facecolor="white")
    axis = figure.add_axes(
        [36.981686 / width, 26.260437 / height, 447.537814 / width, 147.069656 / height]
    )
    layers = np.arange(32)
    axis.set_axisbelow("line")
    for mean, width_value, color in zip(means, halfwidth, COLORS):
        axis.fill_between(
            layers, mean - width_value, mean + width_value, color=color, alpha=0.2, lw=1
        )
    for mean, label, color in zip(means, LABELS, COLORS):
        axis.plot(layers, mean, label=label, color=color, lw=2, marker="o", ms=3, mew=1)
    axis.set(xticks=layers[::5], yticks=[0.2, 0.4, 0.6], xlim=(0, 31), ylim=(0.2, 0.7))
    axis.set_xlabel("Layer Index", fontsize=15)
    axis.set_ylabel("Similarity Score", fontsize=15)
    axis.tick_params(labelsize=11)
    axis.grid(True, color="#b0b0b0", alpha=0.3, lw=0.8)
    axis.legend(loc="upper right", ncol=4, fontsize=11, framealpha=0.8)

    buffer = BytesIO()
    figure.savefig(buffer, format="pdf", metadata={"CreationDate": None})
    with fitz.open(stream=buffer.getvalue(), filetype="pdf") as source, fitz.open() as document:
        page = document.new_page(width=width, height=height)
        page.show_pdf_page(page.rect, source, 0, keep_proportion=False)
        document.save(path, deflate=True, garbage=4, no_new_id=True)


def parse_answer(tokenizer, tokens: np.ndarray) -> dict:
    """Locate animal words and their aliases in one generated answer."""
    ids = tokens.tolist()
    if tokenizer.eos_token_id in ids:
        ids = ids[: ids.index(tokenizer.eos_token_id)]
    parts = [tokenizer.decode(ids[:index], skip_special_tokens=True) for index in range(len(ids) + 1)]
    text, spans = parts[-1], list(map(len, parts))
    stop = set(
        (
            "the a an two in of at there is on near and to for that with from this have are as each it "
            "three one in by while they other their some appears are shows has featuring features picture "
            "image photo scene painting there seen sitting around standing these being can be several "
            "together looks seems which various different also all them having"
        ).split()
    )

    def positions(pattern, skip=()):
        return sorted(
            {
                index
                for match in re.finditer(pattern, text.lower())
                if match[0] not in skip
                for index in range(len(ids))
                if spans[index + 1] > match.start() and spans[index] < match.end()
            }
        )

    content = positions("[a-z]+", stop) or list(range(len(ids)))
    groups = ("bear|teddy", "cat|kitten|kitty|feline", "rabbit|bunny|bunnies|hare")
    hits = [positions(r"\b(?:" + words + r")(?:e?s)?\b") for words in groups]
    query = sorted(set(sum(hits, []))) or content
    return {"text": text, "token_ids": ids, "hits": hits, "content": content, "query": query}


def capture(model_path: Path, image_path: Path, cache_path: Path) -> None:
    """Collect the visual and answer-token cosine measurements into a cache."""
    import torch
    from PIL import Image
    from torch.nn.functional import normalize
    from transformers import AutoProcessor, LlavaForConditionalGeneration

    torch.set_grad_enabled(False)
    processor = AutoProcessor.from_pretrained(str(model_path), local_files_only=True)
    model = LlavaForConditionalGeneration.from_pretrained(
        str(model_path), local_files_only=True, dtype=torch.float16, attn_implementation="sdpa"
    ).eval().cuda()
    layers = model.model.language_model.layers
    prompt = "USER: <image>\n" + QUESTION + " ASSISTANT:"
    image = load_image(image_path)
    background = tuple(int(255 * value) for value in processor.image_processor.image_mean)

    # The original probe uses two rows of token weights and retains the first row.
    weights = torch.zeros(1, 2, 49, device="cuda")
    values = []

    # The first-layer input supplies the visual vectors shared by all 32 layers.
    def initial(module, args, kwargs):
        nonlocal visual
        hidden = args[0] if args else kwargs["hidden_states"]
        visual = normalize(hidden[:, image_slice].float(), dim=-1).transpose(1, 2)

    # Read answer tokens at each MLP input. The prefix offset accounts for the prompt.
    def probe(module, args):
        hidden = normalize(args[0][:, prefix - 1 :].float(), dim=-1)
        values.append((weights @ hidden @ visual)[0, 0])

    answers, measurements, visual = [], [], None
    for seed in SEEDS:
        side, left, top = 1588, 0, 159
        if seed >= 0:
            dx, dy = np.random.default_rng(seed).integers(-34, 35, size=2).tolist()
            side, left, top = 1660, 36 + dx, 195 + dy
        canvas = Image.new("RGB", (side, side), background)
        canvas.paste(image, (left, top))
        inputs = processor(images=[canvas], text=[prompt], return_tensors="pt").to("cuda")
        inputs["pixel_values"] = inputs.pixel_values.half()
        prefix = inputs.input_ids.shape[1]
        image_tokens = torch.where(inputs.input_ids[0] == model.config.image_token_index)[0]
        if len(image_tokens) != 576 or int(image_tokens[-1] - image_tokens[0]) != 575:
            raise ValueError("Expected 576 contiguous image tokens from LLaVA-1.5")
        image_slice = slice(int(image_tokens[0]), int(image_tokens[-1]) + 1)
        torch.manual_seed(max(seed, 0))
        options = (
            dict(do_sample=True, temperature=0.7, top_p=0.9, top_k=0)
            if seed >= 0
            else dict(do_sample=False)
        )
        tokens = model.generate(
            **inputs, max_new_tokens=48, use_cache=True, num_beams=1, **options
        )
        answer = parse_answer(processor.tokenizer, tokens[0, prefix:].cpu())
        answer.update(seed=seed, geometry=[side, left, top])
        answers.append(answer)

        # Replay the answer at fixed length: equal weight per class, then per token.
        ids = torch.zeros((1, 48), device="cuda", dtype=torch.long)
        token_count = len(answer["token_ids"])
        ids[0, :token_count] = torch.tensor(answer["token_ids"], device="cuda")
        mask = torch.zeros_like(ids)
        mask[:, :token_count] = 1
        weights.zero_()
        groups = [group for group in answer["hits"] if group] or [answer["query"]]
        for group in groups:
            weights[0, 0, torch.tensor(group, device="cuda") + 1] += 1 / len(groups) / len(group)
            weights[0, 1, group[-1] + 1] += 1 / len(groups)
        values.clear()
        hooks = [layers[0].register_forward_pre_hook(initial, with_kwargs=True)]
        hooks.extend(layer.mlp.register_forward_pre_hook(probe) for layer in layers)
        try:
            model(
                input_ids=torch.cat([inputs.input_ids, ids], 1),
                pixel_values=inputs.pixel_values,
                attention_mask=torch.cat([inputs.attention_mask, mask], 1),
                use_cache=False,
                logits_to_keep=1,
            )
        finally:
            for hook in hooks:
                hook.remove()
        measurements.append(torch.stack(values).cpu().numpy())

    animal = np.stack(measurements)
    if animal.shape != (65, 32, 576) or not np.isfinite(animal).all():
        raise ValueError("cosine capture did not produce a complete finite array")

    config = [
        dict(prompt=prompt, max_new_tokens=48, temperature=0.7, top_p=0.9, seeds=[-1]),
        dict(prompt=prompt, max_new_tokens=48, temperature=0.7, top_p=0.9, seeds=list(SEEDS[1:])),
    ]
    config[0]["sha256"] = hashlib.sha256(image_path.read_bytes()).hexdigest()
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        cache_path,
        animal=animal,
        answers=json.dumps(answers, ensure_ascii=False),
        config=json.dumps(config, ensure_ascii=False),
    )


def plot_cache(image_path: Path, cache_path: Path, output_path: Path) -> None:
    """Load a capture cache, summarize it, and write the PDF figure."""
    load_image(image_path)
    with np.load(cache_path, allow_pickle=False) as db:
        digest = json.loads(str(db["config"]))[0]["sha256"]
        if digest != hashlib.sha256(image_path.read_bytes()).hexdigest():
            raise ValueError("Use the same image file for capture and plotting")
        mean, halfwidth = summarize(scores(db))
    plot(mean, halfwidth, output_path)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)

    capture_parser = commands.add_parser("capture", help="collect measurements with a local model")
    capture_parser.add_argument("--model", type=Path, required=True, help="local model directory")
    capture_parser.add_argument("--image", type=Path, required=True, help="LLaVA-Bench 018.jpg")
    capture_parser.add_argument("--cache", type=Path, required=True, help="output .npz cache")

    plot_parser = commands.add_parser("plot", help="plot an existing measurement cache")
    plot_parser.add_argument("--image", type=Path, required=True, help="LLaVA-Bench 018.jpg")
    plot_parser.add_argument("--cache", type=Path, required=True, help="input .npz cache")
    plot_parser.add_argument("--output", type=Path, required=True, help="output PDF path")
    return parser


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    if args.command == "capture":
        capture(args.model, args.image, args.cache)
    else:
        plot_cache(args.image, args.cache, args.output)


if __name__ == "__main__":
    main()
