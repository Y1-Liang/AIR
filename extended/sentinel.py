"""Load the public SENTINEL LoRA adapters on a Transformers LLaVA model.

The released adapters were trained with the original LLaVA module names.  In
Transformers 4.50, ``LlavaForConditionalGeneration`` keeps the causal
language model in ``model.language_model`` and the vision projector on the
outer model.  Applying PEFT to the language model only is important: matching
``q_proj`` by suffix on the complete LLaVA model would also modify CLIP's
vision tower.

The public repositories contain one LoRA file and a small
``non_lora_trainables.bin`` file for the multimodal projector.  The latter is
loaded with PyTorch's restricted ``weights_only`` mode and its old projector
names are translated explicitly.  This module does not require ``peft``:
LoRA is merged directly into the language-model Linear weights, which keeps
the loader usable in the minimal Transformers runtime used by the evaluation
jobs.
"""

from __future__ import annotations

import json
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import torch


_TARGET_MODULES = {
    "q_proj",
    "k_proj",
    "v_proj",
    "o_proj",
    "up_proj",
    "down_proj",
    "gate_proj",
}
_EXPECTED_PEFT_TYPE = "LORA"
_EXPECTED_TASK_TYPE = "CAUSAL_LM"


def _walk_attr(root: Any, parts: tuple[str, ...]) -> Any | None:
    value = root
    for part in parts:
        if not hasattr(value, part):
            return None
        value = getattr(value, part)
    return value


def _find_projector(model: Any) -> Any:
    for parts in (
        ("multi_modal_projector",),
        ("model", "multi_modal_projector"),
        ("mm_projector",),
        ("model", "mm_projector"),
    ):
        value = _walk_attr(model, parts)
        if value is not None and hasattr(value, "load_state_dict"):
            return value
    raise TypeError(
        "could not find LlavaMultiModalProjector (expected "
        "multi_modal_projector on the Llava model)"
    )


def _read_and_validate_config(adapter_dir: Path) -> dict[str, Any]:
    config_path = adapter_dir / "adapter_config.json"
    if not config_path.is_file():
        raise FileNotFoundError(f"missing SENTINEL adapter config: {config_path}")
    try:
        config = json.loads(config_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(f"invalid SENTINEL adapter config: {config_path}") from exc
    if not isinstance(config, dict):
        raise ValueError("adapter_config.json must contain a JSON object")

    peft_type = str(config.get("peft_type", "")).upper()
    if peft_type != _EXPECTED_PEFT_TYPE:
        raise ValueError(f"expected a LoRA adapter, got peft_type={peft_type!r}")
    if str(config.get("task_type", "")) != _EXPECTED_TASK_TYPE:
        raise ValueError(
            "SENTINEL adapter must have task_type='CAUSAL_LM', got "
            f"{config.get('task_type')!r}"
        )
    targets = {str(item) for item in config.get("target_modules", [])}
    if targets != _TARGET_MODULES:
        raise ValueError(
            "unexpected SENTINEL target_modules; refusing to inject an "
            f"unrelated adapter: {sorted(targets)!r}"
        )
    base_name = str(config.get("base_model_name_or_path", "")).lower()
    if "llava-v1.5-" not in base_name:
        raise ValueError(
            "this loader only accepts the released LLaVA-v1.5 SENTINEL "
            f"adapters, got base_model_name_or_path={base_name!r}"
        )
    if not (
        (adapter_dir / "adapter_model.safetensors").is_file()
        or (adapter_dir / "adapter_model.bin").is_file()
    ):
        raise FileNotFoundError(
            "missing adapter_model.safetensors (or adapter_model.bin) in "
            f"{adapter_dir}"
        )
    return config


def _projector_key(raw_key: str) -> str | None:
    """Translate one author checkpoint key to a Transformers projector key."""

    marker = None
    for candidate in ("mm_projector.", "multi_modal_projector."):
        if candidate in raw_key:
            marker = candidate
            break
    if marker is None:
        return None
    suffix = raw_key.split(marker, 1)[1]
    if suffix.startswith("0."):
        return "linear_1." + suffix[2:]
    if suffix.startswith("2."):
        return "linear_2." + suffix[2:]
    if suffix.startswith(("linear_1.", "linear_2.")):
        return suffix
    return None


def _load_non_lora_projector(model: Any, adapter_dir: Path) -> None:
    path = adapter_dir / "non_lora_trainables.bin"
    if not path.is_file():
        # Some PEFT exports omit this file.  LoRA itself is still valid, but
        # the caller should know that the released multimodal projector was
        # not part of the local adapter directory.
        return
    try:
        state = torch.load(path, map_location="cpu", weights_only=True)
    except TypeError as exc:
        raise RuntimeError(
            "loading non_lora_trainables.bin requires a PyTorch version with "
            "torch.load(..., weights_only=True)"
        ) from exc
    except Exception as exc:
        raise RuntimeError(f"could not safely load {path}") from exc
    if not isinstance(state, Mapping):
        raise ValueError("non_lora_trainables.bin must contain a tensor mapping")
    if any(not isinstance(value, torch.Tensor) for value in state.values()):
        raise ValueError("non_lora_trainables.bin contains a non-tensor value")

    projector = _find_projector(model)
    expected = set(projector.state_dict())
    translated: dict[str, torch.Tensor] = {}
    for raw_key, value in state.items():
        key = _projector_key(str(raw_key))
        if key is None:
            raise ValueError(f"unexpected non-LoRA SENTINEL key: {raw_key!r}")
        if key in translated:
            raise ValueError(f"duplicate translated projector key: {key!r}")
        translated[key] = value

    missing = expected - set(translated)
    unexpected = set(translated) - expected
    if missing or unexpected:
        raise RuntimeError(
            "SENTINEL projector does not match the loaded Llava model: "
            f"missing={sorted(missing)!r}, unexpected={sorted(unexpected)!r}"
        )
    try:
        projector.load_state_dict(translated, strict=True)
    except (RuntimeError, ValueError) as exc:
        raise RuntimeError("SENTINEL multimodal projector shape mismatch") from exc
