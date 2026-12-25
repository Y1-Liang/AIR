"""Table 17 sensitivity run. Transfer the same bounded perturbation to both models."""

from pathlib import Path
import argparse
import os
import hashlib
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from transformers import CLIPImageProcessor, LlavaForConditionalGeneration


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--steps", type=int, default=5)
    a = p.parse_args()
    model = (
        LlavaForConditionalGeneration.from_pretrained(
            os.environ["MODEL"],
            torch_dtype=torch.float16,
            device_map={"": "cuda:0"},
            local_files_only=True,
            attn_implementation="sdpa",
        )
        .eval()
        .requires_grad_(False)
    )
    vision = model.vision_tower
    del model
    proc = CLIPImageProcessor.from_pretrained(
        os.environ["MODEL"], local_files_only=True
    )
    mean, std = [
        torch.tensor(s, device="cuda").view(1, 3, 1, 1)
        for s in (proc.image_mean, proc.image_std)
    ]

    def embed(t):
        t = F.interpolate(
            t, (336, 336), mode="bicubic", align_corners=False, antialias=True
        )
        return (
            vision(((t - mean) / std).half(), output_hidden_states=True)
            .hidden_states[-2][:, 1:]
            .float()
        )

    root = Path("chair/val2014")
    (a.out / root).mkdir(parents=True, exist_ok=True)
    names = Path("data/shuffled_img_files.txt").read_text().splitlines()
    for i, name in enumerate(names):
        im = np.asarray(
            Image.open(Path(os.environ["IMAGES"]) / root / name).convert("RGB")
        ).copy()
        x = torch.tensor(im, device="cuda").permute(2, 0, 1)[None].float() / 255
        torch.manual_seed(42 + int(hashlib.sha256(name.encode()).hexdigest()[:8], 16))
        with torch.no_grad():
            ref = embed(x)
        adv = (x + torch.empty_like(x).uniform_(-16 / 255, 16 / 255)).clamp(0, 1)
        for _ in range(a.steps):
            adv = adv.detach().requires_grad_(True)
            loss = 100 * (1 - F.cosine_similarity(ref, embed(adv), dim=-1)).mean()
            (grad,) = torch.autograd.grad(loss, adv)
            if not torch.isfinite(grad).all():
                raise ValueError("Nonfinite gradient")
            adv = (
                x + (adv + 4 / 255 * grad.sign() - x).clamp(-16 / 255, 16 / 255)
            ).clamp(0, 1)
        arr = (adv[0].permute(1, 2, 0) * 255).round().byte().cpu().numpy()
        if np.abs(arr.astype(int) - im).max() > 16:
            raise ValueError("Pixel bound exceeded")
        # Keep the benchmark's file names. PNG avoids changes from JPEG recompression.
        Image.fromarray(arr).save(a.out / root / name, format="PNG", compress_level=1)
        if not (i + 1) % 20:
            print("Perturbed", i + 1, flush=True)


if __name__ == "__main__":
    main()
