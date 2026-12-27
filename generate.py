"""Batch-safe LLaVA-1.5 inference for AIR. Requires transformers 4.50.0."""

import argparse, json, math, time, os, collections, hashlib
from pathlib import Path
from types import SimpleNamespace
import torch
import torch.nn.functional as F
from PIL import Image
from transformers import (
    LlavaConfig,
    LlavaForConditionalGeneration,
    CLIPImageProcessor,
    LlamaTokenizerFast,
)
from transformers.models.llama import modeling_llama as ll
from air_utils import GRID, SELECTOR, process_images_patches, select_patches
from extended.controls import RANDOM_CONTROLS

params = {
    "chair": (26, 31, 0.75, 0.31, 64),
    "pope": (10, 25, 0.85, 0.21, 1024),
    "mme": (22, 31, 0.75, 0.11, 1),
    "mmbench": (24, 31, 0.85, 0.16, 1024),
}
params["wild"] = (5, 16, 0.75, 0.32, 1024)


class Adapter:
    def __init__(self, lm, task, memvr_layers=None, memvr_threshold=None):
        self.lm = lm
        self.lo, self.hi, self.threshold, self.ratio, _ = params[task]
        self.air_window = (self.lo, self.hi, self.threshold)
        self.memvr_window = (
            *(memvr_layers or (self.lo, self.hi)),
            self.threshold if memvr_threshold is None else memvr_threshold,
        )
        self.mode = "vanilla"
        self.enh = 1.15
        self.sup = 0.95
        self.last = False
        self.prefill = "causal"
        self.scales = {}
        # Register shared hooks once. Each method activates only its own window.
        gates = set(range(self.lo + 1, self.hi))
        gates.update(range(self.memvr_window[0] + 1, self.memvr_window[1]))
        for i in sorted(gates):
            lm.model.layers[i].register_forward_hook(self.gate(i))
            m = lm.model.layers[i + 1].mlp
            self.scales[i + 1] = (
                m.up_proj.weight.abs().mean(),
                m.down_proj.weight.abs().mean(),
            )
            m.register_forward_hook(self.inject(i + 1))
        # The backbone uses no sequence padding. Use SDPA on the causal prefix,
        # then apply the AIR query/key bias to the text rows only.
        ll.eager_attention_forward = self.attend
        lm.config._attn_implementation = "eager"
        lm.model.config._attn_implementation = "eager"

    def attend(self, module, query, key, value, attention_mask, scaling, **kw):
        n = query.shape[-2]
        active = (self.mode == "air" and self.lo < module.layer_idx < self.hi) or (
            self.mode == "visaug" and 8 < module.layer_idx < 15
        )
        if not active:
            y = F.scaled_dot_product_attention(query, key, value, is_causal=n > 1)
        else:
            start = 611 if n > 611 else 0
            q = query[:, :, start:]
            s = (q @ key.transpose(2, 3)) / math.sqrt(q.shape[-1])
            sim = F.normalize(q, dim=-1, eps=1e-6) @ F.normalize(
                key[:, :, 35:611], dim=-1, eps=1e-6
            ).transpose(-1, -2)
            s[:, :, :, 35:611] += math.log(self.enh) * torch.sigmoid(6 * sim.relu())
            s[:, :, :, :35] += math.log(self.sup)
            if n > 1 and self.prefill == "causal":
                mask = (
                    torch.arange(key.shape[-2], device=q.device)[None, :]
                    > torch.arange(start, n, device=q.device)[:, None]
                )
                s.masked_fill_(mask, torch.finfo(s.dtype).min)
            y = s.softmax(-1, dtype=torch.float32).to(q.dtype) @ value
            if start and self.prefill == "bidirectional":
                # Bidirectional attention covers the known prompt and image only.
                scores = (query[:, :, :start] @ key.transpose(2, 3)) / math.sqrt(
                    q.shape[-1]
                )
                prefix = scores.softmax(-1, dtype=torch.float32).to(q.dtype) @ value
                y = torch.cat([prefix, y], dim=2)
            elif start:
                prefix = F.scaled_dot_product_attention(
                    query[:, :, :start],
                    key[:, :, :start],
                    value[:, :, :start],
                    is_causal=True,
                )
                y = torch.cat([prefix, y], dim=2)
        return y.transpose(1, 2).contiguous(), None

    def gate(self, i):
        def hook(module, args, out):
            if self.mode not in ("air", "memvr") or not self.lo < i < self.hi:
                return
            h = out[0][:, -1]
            if i == self.lo + 1:
                self.fired = torch.zeros(len(h), device=h.device, dtype=torch.bool)
            top = self.lm.lm_head(self.lm.model.norm(h)).float().topk(10).values
            p = top.softmax(-1)
            ent = -(p * torch.log(p)).sum(-1) / math.log(10)
            self.trigger = (~self.fired) & (ent > self.cut) & self.enabled
            self.fired |= self.trigger
            self.steps[-1] += self.trigger.long() * (i + 1)

        return hook

    def inject(self, i):
        def hook(module, args, out):
            if self.mode not in ("air", "memvr") or not self.lo < i - 1 < self.hi:
                return
            # Respect the checkpoint's depth when excluding the final block.
            if i == len(self.lm.model.layers) - 1 and not self.last:
                return
            z = self.fused
            x = args[0]
            up, down = self.scales[i]
            scale = self.scale
            w1 = z * (up / scale)
            w2 = z * (down / scale)
            # A single averaged feature can have a very small projection.
            # Keep its normalization factor in FP32 until after multiplication.
            if z.size(1) == 1:
                hidden = x.float() @ w1.float().transpose(-1, -2)
                w2 = w2.float()
            else:
                hidden = x @ w1.transpose(-1, -2)
            # Multiple crops can push the second FP16 product past 65504.
            # Divide by a power of two before summing over the visual tokens.
            # The mean-magnitude normalization below cancels this scale.
            if hidden.dtype == torch.float16 and z.size(1) > 576:
                hidden = hidden * (1.0 / 16.0)
            aug = hidden @ w2
            factor = out.abs().mean((1, 2), keepdim=True) / aug.abs().mean(
                (1, 2), keepdim=True
            ).clamp_min(1e-7)
            return torch.where(
                self.trigger[:, None, None],
                out * (1 - self.mix) + (factor * aug).to(out.dtype) * self.mix,
                out,
            )

        return hook

    def setup(self, mode, features):
        self.mode = mode
        self.lo, self.hi, self.cut = self.memvr_window if mode == "memvr" else self.air_window
        self.mix = 0.12 if mode == "memvr" else self.ratio
        self.steps = []
        if mode not in ("air", "memvr"):
            return
        self.enabled = torch.tensor([v is not None for v in features], device="cuda")
        d = max([1] + [len(v) for v in features if v is not None])
        self.fused = torch.zeros(
            (len(features), d, self.lm.config.hidden_size), dtype=torch.float16, device="cuda"
        )
        self.scale = torch.ones(
            (len(features), 1, 1), dtype=torch.float16, device="cuda"
        )
        for j, z in enumerate(features):
            if z is not None:
                self.fused[j, : len(z)] = z
                self.scale[j] = z.abs().mean()


def load(task, source):
    rows = []
    if task == "chair":
        for i, f in enumerate(
            Path("data/shuffled_img_files.txt").read_text().splitlines()
        ):
            rows.append(
                dict(
                    id=i,
                    image_id=int(f[-10:-4]),
                    image="chair/val2014/" + f,
                    text="Please describe this image in detail.",
                )
            )
    else:
        for i, line in enumerate(
            Path(source or ("mme.jsonl" if task == "mme" else "pope/questions.jsonl"))
            .read_text()
            .splitlines()
        ):
            q = json.loads(line)
            q["id"] = i
            q["image"] = task + "/" + q["image"]
            if task == "pope":
                q["text"] += " Please just answer yes or no."
            rows.append(q)
    return rows


def pad(im, ip):
    w, h = im.size
    size = max(w, h)
    out = Image.new("RGB", (size, size), tuple(int(v * 255) for v in ip.image_mean))
    out.paste(im, ((size - w) // 2, (size - h) // 2))
    return out


@torch.inference_mode()
def run(a):
    if a.task in ["coco", "aokvqa", "gqa"]:
        a.source = "data/" + a.task + ".jsonl"
        a.task = "pope"
    elif a.task != "chair":
        a.source = "data/" + a.task + ".jsonl"
    if a.rows:
        rows = [json.loads(s) for s in Path(a.rows).read_text(encoding="utf8").splitlines()]
        if [q["id"] for q in rows] != list(range(len(rows))):
            raise ValueError("Expected consecutive input IDs")
        if any(Path(q["image"]).is_absolute() or ".." in Path(q["image"]).parts for q in rows):
            raise ValueError("Image name must be relative to the benchmark directory")
    else:
        rows = load(a.task, a.source)
    if not 0 <= a.layers[0] < a.layers[1] or a.batch < 1:
        raise ValueError("Invalid layer range or batch size")
    if a.layers:
        params[a.task] = (*a.layers, *params[a.task][2:])
    lo, hi, cut, mix, cap = params[a.task]
    params[a.task] = (lo, hi, a.threshold, a.ratio, a.max_tokens or cap)
    if a.dataset:
        rows = [r for r in rows if r["dataset"] == a.dataset]
    if a.by_image:
        ix = {k: i for i, k in enumerate(sorted({r["image"] for r in rows}))}
        rows = [r for r in rows if ix[r["image"]] % a.shards == a.shard]
    else:
        rows = [r for r in rows if r["id"] % a.shards == a.shard]
    if a.limit:
        rows = rows[: a.limit]
    if a.ready:
        rows = [r for r in rows if (Path(a.images) / r["image"]).is_file()]
    assert rows
    root = a.model
    depth = LlavaConfig.from_pretrained(root, local_files_only=True).text_config.num_hidden_layers
    if a.layers[1] >= depth:
        raise ValueError(f"Layer range {a.layers} exceeds the {depth}-layer backbone")
    if a.memvr_layers and not 0 <= a.memvr_layers[0] < a.memvr_layers[1] < depth:
        raise ValueError(f"Invalid MemVR range for the {depth}-layer backbone")
    if a.memvr_threshold is not None and not 0 <= a.memvr_threshold <= 1:
        raise ValueError("MemVR entropy threshold must be in [0, 1]")
    tok = LlamaTokenizerFast.from_pretrained(root, local_files_only=True)
    ip = CLIPImageProcessor.from_pretrained(root, local_files_only=True)
    model = LlavaForConditionalGeneration.from_pretrained(
        root,
        torch_dtype=torch.float16,
        device_map={"": "cuda:0"},
        local_files_only=True,
        attn_implementation=a.vision,
    ).eval()
    if a.adapter:
        from extended.merge_adapter import merge
        merge(model, Path(a.adapter))
    lm = model.language_model
    if a.rows:
        rows.sort(key=lambda q: len(tok(q["text"]).input_ids))
    adapt = Adapter(lm, a.task, a.memvr_layers, a.memvr_threshold)
    adapt.enh, adapt.sup, adapt.last = a.enhance, a.suppress, a.include_last
    adapt.prefill = a.prefill
    persona = a.persona or ("human" if a.task in ("mme", "mmbench", "wild") else "user")
    system = f"A chat between a curious {persona} and an artificial intelligence assistant. The assistant gives helpful, detailed, and polite answers to the {persona}'s questions. USER: "
    pre = tok(system).input_ids
    if len(pre) != 35:
        raise ValueError("Expected 35 tokens before the image")
    print("CONFIG", vars(a), params[a.task], len(pre), len(rows), flush=True)

    def enc(pv):
        return model.get_image_features(pv.half().cuda(), -2, "default")

    def features(path):
        im = Image.open(Path(a.images) / path).convert("RGB")
        raw = pad(im, ip) if a.task in ("mme", "mmbench", "wild") else im
        px = ip.preprocess(raw, return_tensors="pt")["pixel_values"]
        z = enc(px)[0]
        vals = {
            "vanilla": (None, {}),
            "visaug": (None, {}),
            "memvr": (z, {}),
        }
        if "vcd" in a.methods:
            from vcd_add_noise import add_diffusion_noise

            stem = Path(path).stem.split("_")[-1]
            key = (
                int(stem)
                if stem.isdecimal() and len(stem) < 15
                else int(hashlib.sha256(path.encode()).hexdigest()[:8], 16)
            )
            torch.manual_seed(42 + key)
            vals["vcd"] = (enc(add_diffusion_noise(px, 500))[0], {})
        if a.control in ("full", "reduced_only"):
            from air_utils import filter_tokens

            tokens = z if a.control == "full" else filter_tokens(z)
            info = {"control": a.control, "used": [], "global_tokens": len(tokens)}
            vals["air"] = (tokens, {"patch": info})
        elif "air" in a.methods:
            v = process_images_patches([im], ip, SimpleNamespace(patch_grid=GRID))
            views = enc(v)
            if a.control == "ot_only":
                from extended.controls import ot_only

                vals["air"] = ot_only(z, views, a.ot_tau)
            else:
                fused, info = select_patches(z, views, tau=a.ot_tau)
                vals["air"] = (fused, {"patch": info})
                if a.control:
                    from extended.controls import modify

                    vals["air"] = modify(z, views, info, path, a.control)
        return z, vals

    def generate(x, cap, neg=None):
        cache = None
        outputs = []
        done = torch.zeros(x.shape[0], dtype=torch.bool, device="cuda")
        invalid = torch.zeros_like(done)
        if neg is not None:
            x = torch.cat((x, neg))
        for step in range(cap):
            adapt.steps.append(torch.zeros_like(done, dtype=torch.long))
            out = lm.model(inputs_embeds=x, use_cache=True, past_key_values=cache)
            cache = out.past_key_values
            logits = lm.lm_head(out.last_hidden_state[:, -1]).float()
            if neg is not None:
                pos, alt = logits.chunk(2)
                logits = (2 * pos - alt).masked_fill(
                    pos < pos.amax(-1, keepdim=True) + math.log(0.1), -torch.inf
                )
            invalid |= ~done & ~torch.isfinite(logits.amax(dim=-1))
            ids = logits.argmax(-1)
            ids = ids.masked_fill(done, tok.eos_token_id)
            done |= ids.eq(tok.eos_token_id)
            outputs.append(ids)
            if step + 1 == cap or done.all():
                break
            x = lm.get_input_embeddings()(ids[:, None])
            if neg is not None:
                x = torch.cat((x, x))
        if invalid.any():
            raise FloatingPointError("Nonfinite token scores during decoding")
        ret = []
        for ids, trigs in zip(
            torch.stack(outputs, 1).tolist(), torch.stack(adapt.steps, 1).tolist()
        ):
            n = ids.index(tok.eos_token_id) if tok.eos_token_id in ids else len(ids)
            answer = tok.decode(ids[:n], skip_special_tokens=True).strip()
            if (a.task == "chair" or a.tag in {"amber", "object"}) and not answer:
                raise ValueError(f"Empty caption during {a.tag} generation")
            ret.append(
                (
                    answer,
                    n,
                    sum(t > 0 for t in trigs[:n]),
                    trigs[0],
                )
            )
        return ret

    dest = Path(a.out)
    dest.mkdir(parents=True, exist_ok=True)
    files = {m: dest / (a.tag + "_" + m + ".jsonl") for m in a.methods}
    options = dest / (a.tag + ".config.json")
    signature = dict(vars(a), selector=SELECTOR, settings=list(params[a.task]))
    for key in ("rows", "adapter", "control", "memvr_layers", "memvr_threshold"):
        if signature[key] is None:
            del signature[key]
    if a.rows:
        signature["input_sha256"] = hashlib.sha256(Path(a.rows).read_bytes()).hexdigest()
    if options.exists() and json.loads(options.read_text()) != signature:
        raise RuntimeError("Tag has a different configuration")
    if not options.exists() and any(f.exists() for f in files.values()):
        raise RuntimeError("Refusing to mix untracked predictions")
    options.write_text(json.dumps(signature, indent=2))
    done = {
        m: (
            {json.loads(l)["id"] for l in f.read_text().splitlines()}
            if f.exists()
            else set()
        )
        for m, f in files.items()
    }
    rows = [q for q in rows if not all(q["id"] in done[m] for m in files)]
    # HallusionBench includes questions with no visual input. No method
    # receives an image or activates visual attention on these questions.
    text_only = [q for q in rows if str(q.get("visual_input")) == "0"]
    rows = [q for q in rows if str(q.get("visual_input")) != "0"]
    if text_only:
        adapt.setup("vanilla", [])
        for q in text_only:
            ids = tok(system + "\n" + q["text"] + " ASSISTANT:").input_ids
            x = lm.get_input_embeddings()(torch.tensor([ids], device="cuda"))
            answer, n, hits, first = generate(x, params[a.task][-1])[0]
            row = dict(q, caption=answer, tokens=n, triggers=hits, first_injection=first)
            for m, file in files.items():
                if q["id"] not in done[m]:
                    with file.open("a", encoding="utf8") as f:
                        print(json.dumps(row), file=f)
                    done[m].add(q["id"])
    grouped = collections.defaultdict(list)
    for q in rows:
        grouped[q["image"]].append(q)
    start = time.time()
    paths = list(grouped)
    for st in range(0, len(paths), a.batch):
        part = paths[st : st + a.batch]
        if a.wait_images:
            deadline = time.time() + 1800
            while True:
                available = [p for p in paths[st:] if (Path(a.images) / p).is_file()]
                if len(available) >= len(part):
                    break
                if time.time() > deadline:
                    raise TimeoutError("Waiting for image inputs")
                time.sleep(5)
            part = available[: len(part)]
            used = set(part)
            paths[st:] = part + [p for p in paths[st:] if p not in used]
        feat = {path: features(path) for path in part}
        # Group equal-length prompts to avoid any sequence padding. Identical prompts
        # on the same image across POPE splits share a deterministic prediction.
        groups = collections.defaultdict(dict)
        for path in part:
            for q in grouped[path]:
                ids = tuple(tok("\n" + q["text"] + " ASSISTANT:").input_ids[1:])
                groups[len(ids)].setdefault((path, ids), []).append(q)
        for batch in groups.values():
            items = list(batch)
            for offset in range(0, len(items), a.batch):
                keys = items[offset : offset + a.batch]
                ids = torch.tensor([list(t) for path, t in keys], device="cuda")
                embeds = lm.get_input_embeddings()
                p = embeds(torch.tensor([pre], device="cuda")).expand(len(keys), -1, -1)
                z = torch.stack([feat[path][0] for path, t in keys])
                x = torch.cat([p, z, embeds(ids)], dim=1)
                for m, file in files.items():
                    vals = [feat[path][1][m] for path, t in keys]
                    adapt.setup(m, [v[0] for v in vals])
                    neg = (
                        torch.cat(
                            [p, torch.stack([v[0] for v in vals]), embeds(ids)], dim=1
                        )
                        if m == "vcd"
                        else None
                    )
                    result = generate(x, params[a.task][-1], neg)
                    with file.open("a") as f:
                        for key, (_, extra), (answer, n, hits, first) in zip(
                            keys, vals, result
                        ):
                            for q in batch[key]:
                                if q["id"] in done[m]:
                                    continue
                                row = dict(
                                    q,
                                    caption=answer,
                                    tokens=n,
                                    triggers=hits,
                                    first_injection=first,
                                    **extra,
                                )
                                print(json.dumps(row), file=f)
                                done[m].add(q["id"])
        print(
            "PROGRESS",
            st + len(part),
            len(paths),
            {m: len(v) for m, v in done.items()},
            round(time.time() - start, 1),
            flush=True,
        )
    print("COMPLETE", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument(
        "--task",
        choices=["chair", "coco", "aokvqa", "gqa", "mme", "mmbench", "wild"],
        required=True,
    )
    p.add_argument("--model", default=os.environ.get("MODEL", "models/llava-1.5-7b-hf"))
    p.add_argument("--images", default=os.environ.get("IMAGES", "images"))
    p.add_argument("--out", default="runs")
    p.add_argument("--ot-tau", type=float, default=0.06)
    p.add_argument("--threshold", type=float, required=True)
    p.add_argument("--ratio", type=float, required=True)
    p.add_argument("--max-tokens", type=int)
    p.add_argument("--enhance", type=float, default=1.15)
    p.add_argument("--suppress", type=float, default=0.95)
    p.add_argument("--include-last", action="store_true")
    p.add_argument("--vision", choices=["sdpa", "eager"], default="sdpa")
    p.add_argument("--prefill", choices=["causal", "bidirectional"], default="causal")
    p.add_argument(
        "--methods",
        nargs="+",
        choices=["air", "vanilla", "memvr", "vcd", "visaug"],
        default=["air"],
    )
    p.add_argument("--tag", required=True)
    p.add_argument("--layers", nargs=2, type=int, required=True)
    p.add_argument("--memvr-layers", nargs=2, type=int, help="Separate MemVR layer bounds")
    p.add_argument("--memvr-threshold", type=float, help="Separate MemVR entropy threshold")
    p.add_argument("--persona", choices=["human", "user"])
    p.add_argument("--by-image", action="store_true")
    p.add_argument("--wait-images", action="store_true")
    p.add_argument("--limit", type=int)
    p.add_argument("--batch", type=int, default=12)
    p.add_argument("--shards", type=int, default=1)
    p.add_argument("--shard", type=int, default=0)
    p.add_argument("--source")
    p.add_argument("--rows", help="Use a prepared extended benchmark JSONL")
    p.add_argument("--adapter", help="Local SENTINEL adapter directory")
    p.add_argument(
        "--control",
        choices=[
            "random",
            *RANDOM_CONTROLS,
            "noise",
            "average",
            "full",
            "ot_only",
            "reduced_only",
        ],
    )
    p.add_argument("--dataset")
    p.add_argument("--ready", action="store_true")
    a = p.parse_args()
    if a.control and "air" not in a.methods:
        p.error("--control requires AIR")
    run(a)
