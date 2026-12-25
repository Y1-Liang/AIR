"""Matched-count visual controls for Tables 18 and 21."""

import hashlib
import torch
from air_utils import filter_tokens, transport_cost


def modify(z, views, info, path, kind):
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
    elif kind == "full":
        keep, global_tokens = [], z
    elif kind == "ot_only":
        costs = transport_cost(z, views)
        keep = (costs <= info["tau"]).nonzero().flatten().tolist()
        record["full_distances"] = costs.tolist()
        global_tokens = z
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
