"""AIR image preprocessing and uniform-marginal patch transport (Eqs. 7–13)."""

import math

import torch
import torch.nn.functional as F
from PIL import Image


def process_images_patches(images, image_processor, model_cfg):
    """Split each image into a (rows x cols) grid, upsample each patch back to
    the original image size, then run the image processor on every patch.

    Returns a single Tensor of shape [K, 3, Hc, Wc] when given one image, or a
    list of such tensors otherwise.
    """
    new_images = []
    rows, cols = getattr(model_cfg, "patch_grid", GRID)
    interp = getattr(model_cfg, "patch_upsample_interpolation", Image.BICUBIC)

    for img in images:
        assert isinstance(
            img, Image.Image
        ), "process_images_patches expects PIL.Image inputs"
        W, H = img.size

        xs = [int(round(i * W / cols)) for i in range(cols + 1)]
        ys = [int(round(j * H / rows)) for j in range(rows + 1)]

        patch_tensors = []
        for r in range(rows):
            for c in range(cols):
                x0, x1 = xs[c], xs[c + 1]
                y0, y1 = ys[r], ys[r + 1]
                patch = img.crop((x0, y0, x1, y1))
                patch_up = patch.resize((W, H), resample=interp)
                pv = image_processor.preprocess(patch_up, return_tensors="pt")[
                    "pixel_values"
                ][0]
                patch_tensors.append(pv)

        new_images.append(torch.stack(patch_tensors, dim=0))

    return new_images[0] if len(new_images) == 1 else new_images


GRID = (3, 4)
TOP_Q = 100
TAU = 0.06
EPSILON = 0.05
STEPS = 50
SELECTOR = "grid3x4-l2far100-uniform-cosine-eps05-it50-global-plus-kept-v1"


def filter_tokens(tokens, q=TOP_Q):
    """Top Q by decreasing Euclidean distance from the image prototype."""
    x = tokens.float()
    distance = torch.linalg.vector_norm(x - x.mean(0), dim=-1)
    return tokens[distance.topk(q, largest=True).indices]


def transport_cost(reduced, views):
    """One cosine-cost matrix per crop. Each transport plan has unit mass."""
    x = F.normalize(reduced.float(), dim=-1)
    y = F.normalize(views.float(), dim=-1)
    cost = (1 - x @ y.transpose(1, 2)).clamp_min(0)
    kernel = (-cost / EPSILON).exp()
    v = torch.ones_like(kernel[:, 0, :])
    for _ in range(STEPS):
        u = (1 / cost.size(1)) / (kernel @ v.unsqueeze(-1)).squeeze(-1).clamp_min(1e-30)
        v = (1 / cost.size(2)) / (kernel.transpose(1, 2) @ u.unsqueeze(-1)).squeeze(
            -1
        ).clamp_min(1e-30)
    return (kernel * u.unsqueeze(-1) * v.unsqueeze(1) * cost).sum((1, 2))


@torch.no_grad()
def select_patches(original, views, *, tau=TAU):
    """Keep reduced global tokens and append all passing crops in grid order."""
    if views.ndim != 3 or views.size(0) != math.prod(GRID):
        raise ValueError("Expected a 3 x 4 grid of patch embeddings")
    with torch.autocast(device_type=original.device.type, enabled=False):
        reduced = filter_tokens(original)
        costs = transport_cost(reduced, views)
    if not costs.isfinite().all():
        raise ValueError("Nonfinite OT distance")
    if not 0 <= tau <= 2:
        raise ValueError("OT threshold must be between 0 and 2")
    keep = (costs <= tau).nonzero().flatten()
    fused = torch.cat((reduced, views[keep].flatten(0, 1)), dim=0)
    return fused, dict(kept=keep.tolist(), distances=costs.tolist(), tau=tau)
