"""
Utilities for the AIR method:

* `process_images_patches` — split each image into a row x col grid, upsample
  each patch back to original size, and run the LLaVA image processor on each.
  Used to build the augmented multi-view set fed to the patched forward.
* `filter_tokens` — keep the top-K visual tokens that are closest in cosine to the
  prototype (mean), used as the candidate set per view.
* `get_entropy_weight`, `Sinkhorn`, `optimal_transport` — entropy-weighted
  optimal-transport matcher across views.
"""

import ast
import math

import torch
import torch.nn.functional as F
from PIL import Image


def divide_to_patches(image, patch_size):
    patches = []
    width, height = image.size
    for i in range(0, height, patch_size):
        for j in range(0, width, patch_size):
            box = (j, i, j + patch_size, i + patch_size)
            patches.append(image.crop(box))
    return patches


def select_best_resolution(original_size, possible_resolutions):
    original_width, original_height = original_size
    best_fit = None
    max_effective_resolution = 0
    min_wasted_resolution = float("inf")

    for width, height in possible_resolutions:
        scale = min(width / original_width, height / original_height)
        downscaled_width, downscaled_height = int(original_width * scale), int(
            original_height * scale
        )
        effective_resolution = min(
            downscaled_width * downscaled_height, original_width * original_height
        )
        wasted_resolution = (width * height) - effective_resolution

        if effective_resolution > max_effective_resolution or (
            effective_resolution == max_effective_resolution
            and wasted_resolution < min_wasted_resolution
        ):
            max_effective_resolution = effective_resolution
            min_wasted_resolution = wasted_resolution
            best_fit = (width, height)

    return best_fit


def resize_and_pad_image(image, target_resolution):
    original_width, original_height = image.size
    target_width, target_height = target_resolution

    scale_w = target_width / original_width
    scale_h = target_height / original_height

    if scale_w < scale_h:
        new_width = target_width
        new_height = min(math.ceil(original_height * scale_w), target_height)
    else:
        new_height = target_height
        new_width = min(math.ceil(original_width * scale_h), target_width)

    resized_image = image.resize((new_width, new_height))
    new_image = Image.new("RGB", (target_width, target_height), (0, 0, 0))
    paste_x = (target_width - new_width) // 2
    paste_y = (target_height - new_height) // 2
    new_image.paste(resized_image, (paste_x, paste_y))
    return new_image


def process_anyres_image(image, processor, grid_pinpoints):
    if isinstance(grid_pinpoints, list):
        possible_resolutions = grid_pinpoints
    else:
        possible_resolutions = ast.literal_eval(grid_pinpoints)
    best_resolution = select_best_resolution(image.size, possible_resolutions)
    image_padded = resize_and_pad_image(image, best_resolution)
    patches = divide_to_patches(image_padded, processor.crop_size["height"])
    image_original_resize = image.resize(
        (processor.size["shortest_edge"], processor.size["shortest_edge"])
    )
    image_patches = [image_original_resize] + patches
    image_patches = [
        processor.preprocess(image_patch, return_tensors="pt")["pixel_values"][0]
        for image_patch in image_patches
    ]
    return torch.stack(image_patches, dim=0)


def expand2square(pil_img, background_color):
    width, height = pil_img.size
    if width == height:
        return pil_img
    if width > height:
        result = Image.new(pil_img.mode, (width, width), background_color)
        result.paste(pil_img, (0, (width - height) // 2))
        return result
    result = Image.new(pil_img.mode, (height, height), background_color)
    result.paste(pil_img, ((height - width) // 2, 0))
    return result


def process_images_patches(images, image_processor, model_cfg):
    """Split each image into a (rows x cols) grid, upsample each patch back to
    the original image size, then run the image processor on every patch.

    Returns a single Tensor of shape [K, 3, Hc, Wc] when given one image, or a
    list of such tensors otherwise.
    """
    new_images = []
    rows, cols = getattr(model_cfg, "patch_grid", (2, 3))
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


def sinkhorn(M, tau_t=0.001, gamma=0, iter=20):
    row, col = M.shape
    P = F.softmax(M / tau_t, dim=1)
    P /= row
    if gamma > 0:
        q = torch.sum(P, dim=0, keepdim=True)
        q = q**gamma
        q /= torch.sum(q)
    for _ in range(iter):
        P /= torch.sum(P, dim=0, keepdim=True)
        if gamma > 0:
            P *= q
        else:
            P /= col
        P /= torch.sum(P, dim=1, keepdim=True)
        P /= row
    return P


def calculate_batch_entropy(logits):
    return -(logits.softmax(-1) * logits.log_softmax(-1)).sum(-1)


@torch.no_grad()
def get_entropy_weight(output, img_t=0.5, text_t=0.5):
    with torch.cuda.amp.autocast():
        image_entropy = calculate_batch_entropy(output.mean(1))
        image_weights = F.softmax(-image_entropy / img_t, dim=-1)

        _, n_des, n_cls = output.shape
        anchor = output[0].mean(0)[None, None, :].repeat(n_des, n_cls, 1)
        output_des = output[0].unsqueeze(-1)
        scatter_indices = (
            torch.arange(n_cls)[None, :, None].repeat(n_des, 1, 1).to(output_des.device)
        )
        anchor.scatter_(dim=2, index=scatter_indices, src=output_des)
        text_entropy = calculate_batch_entropy(anchor)
        text_weights = F.softmax(-text_entropy.t() / text_t, dim=-1)

    return image_weights, text_weights


def Sinkhorn(K, u, v):
    r = torch.ones_like(u)
    c = torch.ones_like(v)
    thresh = 1e-2
    for _ in range(100):
        r0 = r
        r = u / torch.matmul(K, c.unsqueeze(-1)).squeeze(-1)
        c = v / torch.matmul(K.permute(0, 2, 1).contiguous(), r.unsqueeze(-1)).squeeze(
            -1
        )
        if (r - r0).abs().mean().item() < thresh:
            break
    T = torch.matmul(r.unsqueeze(-1), c.unsqueeze(-2)) * K
    return T


def optimal_transport(logits, logit_scale, image_weights, text_weights):
    eps = 0.1
    sim = logits / 100
    sim = sim.permute(2, 0, 1)

    wdist = 1.0 - sim
    with torch.no_grad():
        KK = torch.exp(-wdist / eps)
        T = Sinkhorn(KK, image_weights, text_weights)
        T = T.permute(1, 2, 0)
    assert not torch.isnan(T).any()

    return torch.sum(T * logits, dim=(0, 1)).unsqueeze(0), T


def filter_tokens(tokens):
    """Keep the 100 visual tokens with the largest cosine similarity to the prototype."""
    prototype = tokens.mean(dim=0, keepdim=True)
    cos_dis = F.cosine_similarity(prototype, tokens)
    _, sort_index = torch.sort(cos_dis)
    used_index = torch.sort(sort_index[-100:])[0]
    return tokens[used_index]
