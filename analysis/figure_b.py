"""读取 data/figure_b.npz，绘制 Figure1b.pdf。"""
import argparse
import json
from io import BytesIO
from pathlib import Path

import fitz
import numpy as np
from matplotlib import rcParams
from matplotlib.figure import Figure

ROOT = Path(__file__).resolve().parent
REGIONS = {
    "Patch 1": (695, 71, 1588, 800),
    "Patch 2": (10, 11, 804, 721),
    "Original Image": (0, 0, 1588, 1270),
    "Patch 3": (469, 485, 1211, 1218),
}
COLORS = ("#ff7878", "#005aa3", "#3cba54", "#ffa600")


def region_weights(geometry, image_size):
    """将 24×24 网格映回原画。局部框平均五种尺度，整图只去掉填充。"""
    side, left, top = geometry.T[:, :, None]
    row, col = (np.indices((24, 24)).reshape(2, -1) + .5) / 24
    # 将实际图像坐标换算到原画的标注尺寸。
    sx, sy = np.array(REGIONS["Original Image"][2:]) / image_size
    x, y = (side * col - left) * sx, (side * row - top) * sy
    regions = []
    for name, (x0, y0, x1, y1) in REGIONS.items():
        scales = [1] if name == "Original Image" else [.5, .5625, .625, .6875, .75]
        weights = []
        for scale in scales:
            dx, dy = (x1-x0)*(1-scale)/2, (y1-y0)*(1-scale)/2
            mask = (x >= x0+dx) & (x < x1-dx) & (y >= y0+dy) & (y < y1-dy)
            weights.append(mask / mask.sum(axis=1, keepdims=True))
        regions.append(np.mean(weights, axis=0))
    return np.stack(regions, axis=1)


def win_rate(layer, reference):
    """比参照位置高记 1 分，相同记半分，低记 0 分。"""
    selected = reference > 0
    ref = layer[0, selected]
    value = layer[1:, :, None]
    points = (value > ref) + 0.5 * (value == ref)
    return points @ reference[selected]


def scores(path):
    with np.load(path) as data:
        values = data["animal"]
        answers = json.loads(str(data["answers"]))
        image_size = data.get("image_size", REGIONS["Original Image"][2:])
    weights = region_weights(np.array([a["geometry"] for a in answers]), image_size)
    reference = weights[0, :2].mean(axis=0)  # 参照图的两个前景区域各占一半
    wins = np.stack([win_rate(layer, reference) for layer in values.swapaxes(0, 1)], axis=1)
    samples = weights[1:] @ wins.transpose(0, 2, 1)  # 64 次采样 × 4 个区域 × 32 层
    mean = samples.mean(axis=0)
    return mean, np.abs(samples - mean).mean(axis=0)


def plot(mean, halfwidth, output):
    rcParams.update({"pdf.fonttype": 42, "font.family": "DejaVu Sans", "path.simplify": False})
    # 沿用原图的画幅、边距和字体缩放。
    fig = Figure(figsize=(490/.68448/72, 177/.64/72))
    ax = fig.add_axes([36.981686/490, 26.260437/177, 447.537814/490, 147.069656/177])
    layers = np.arange(32)
    for y, h, label, color in zip(mean, halfwidth, REGIONS, COLORS):
        ax.fill_between(layers, y-h, y+h, color=color, alpha=.2)
        ax.plot(layers, y, "o-", label=label, color=color, lw=2, ms=3)
    ax.set(xlim=(0, 31), xticks=layers[::5], ylim=(.2, .7), yticks=[.2, .4, .6])
    ax.set_xlabel("Layer Index", fontsize=15)
    ax.set_ylabel("Similarity Score", fontsize=15)
    ax.tick_params(labelsize=11)
    ax.grid(alpha=.3)
    ax.legend(loc="upper right", ncol=4, fontsize=11)

    buf = BytesIO()
    fig.savefig(buf, format="pdf", metadata={"CreationDate": None})
    with fitz.open(stream=buf.getvalue(), filetype="pdf") as src, fitz.open() as pdf:
        page = pdf.new_page(width=490, height=177)
        page.show_pdf_page(page.rect, src, 0, keep_proportion=False)
        pdf.save(output, deflate=True, garbage=4, no_new_id=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--npz", type=Path, default=ROOT / "data/figure_b.npz")
    parser.add_argument("--out", type=Path, default=ROOT)
    args = parser.parse_args()
    mean, halfwidth = scores(args.npz)
    args.out.mkdir(parents=True, exist_ok=True)
    plot(mean, halfwidth, args.out / "Figure1b.pdf")
