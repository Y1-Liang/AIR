"""Component ablations and matched visual controls for Tables 6, 18 and 21."""

import hashlib
import torch
from air_utils import filter_tokens, transport_cost


def ot_only(z, views, tau):
    """Evaluate crop transport using every global token as the source."""
    if not 0 <= tau <= 2:
        raise ValueError("OT threshold must be between 0 and 2")
    with torch.autocast(device_type=z.device.type, enabled=False):
        costs = transport_cost(z, views)
    if not costs.isfinite().all():
        raise ValueError("Nonfinite OT distance")
    keep = (costs <= tau).nonzero().flatten()
    fused = torch.cat((z, views[keep].flatten(0, 1)), dim=0)
    info = {
        "control": "ot_only",
        "global_tokens": len(z),
        "tau": tau,
        "distances": costs.tolist(),
        "kept": keep.tolist(),
        "used": keep.tolist(),
    }
    return fused, {"patch": info}


def modify(z, views, info, path, kind):
    if kind not in ("random", "average", "noise"):
        raise ValueError(f"Unknown visual control: {kind}")
    rng = torch.Generator(device=z.device)
    rng.manual_seed(42 + int(hashlib.sha256(path.encode()).hexdigest()[:8], 16))
    record = dict(info, control=kind)
    keep = info["kept"]
    global_tokens = filter_tokens(z)
    if kind == "random":
        keep = (
            torch.randperm(len(views), generator=rng, device=z.device)[: len(keep)]
            .sort()
            .values.tolist()
        )
    record["used"] = [] if kind == "average" else keep
    if kind == "average":
        fused = z.float().mean(0, keepdim=True).to(z.dtype)
    else:
        selected = views[keep].flatten(0, 1)
        if kind == "noise" and selected.numel():
            noise = torch.randn(selected.shape, generator=rng, device=z.device)
            selected = (selected.float() + 0.1 * selected.float().std() * noise).to(
                z.dtype
            )
        fused = torch.cat([global_tokens, selected])
    return fused, {"patch": record}
