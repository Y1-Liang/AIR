"""Merge the released LLaVA SENTINEL LoRA pairs directly, without training code."""

from pathlib import Path
import torch
from safetensors import safe_open
from extended.sentinel import _load_non_lora_projector, _read_and_validate_config


@torch.no_grad()
def merge(model, folder):
    folder = Path(folder)
    config = _read_and_validate_config(folder)
    scale = float(config["lora_alpha"]) / config["r"]
    layers = model.language_model.model.layers
    names = {
        f"model.layers.{i}.{block}.{name}"
        for i in range(len(layers))
        for block, projections in [
            ("mlp", ["gate_proj", "up_proj", "down_proj"]),
            ("self_attn", ["q_proj", "k_proj", "v_proj", "o_proj"]),
        ]
        for name in projections
    }
    expected = {
        f"base_model.model.{key}.lora_{part}.weight" for key in names for part in "AB"
    }
    with safe_open(
        folder / "adapter_model.safetensors", framework="pt", device="cpu"
    ) as f:
        if set(f.keys()) != expected:
            raise ValueError("Adapter keys do not match the language backbone")
        for name in sorted(names):
            w = model.language_model.get_submodule(name).weight
            a, b = [
                f.get_tensor(f"base_model.model.{name}.lora_{k}.weight").to(
                    w.device, torch.float32
                )
                for k in "AB"
            ]
            if a.shape != (config["r"], w.size(1)) or b.shape != (
                w.size(0),
                config["r"],
            ):
                raise ValueError("Unexpected LoRA rank or projection size")
            w.copy_(torch.addmm(w.float(), b, a, alpha=scale))
            if not torch.isfinite(w).all():
                raise ValueError("Nonfinite merged projection")
    if not (folder / "non_lora_trainables.bin").is_file():
        raise FileNotFoundError("SENTINEL projector file is required")
    _load_non_lora_projector(model, folder)
    print("Merged", len(names), "SENTINEL LoRA pairs and loaded projector", flush=True)
