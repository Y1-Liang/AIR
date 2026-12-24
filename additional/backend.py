"""Checksum-pinned original backbones with per-example AIR hooks."""

import hashlib, importlib, math, sys, types
from pathlib import Path
from vcd_add_noise import add_diffusion_noise
import torch
import torch.nn.functional as F
from torchvision import transforms
from PIL import Image
from additional.weights import verify
from air_utils import filter_tokens, get_entropy_weight, optimal_transport


def load_modules(key, root):
    """Import only the pinned local checkpoint sources. Disable Qwen's drawing font fetch."""
    verify(key, root, code_only=True)
    pkg = "_air_" + key
    mod = types.ModuleType(pkg)
    mod.__path__ = [str(root)]
    sys.modules[pkg] = mod

    def module(name):
        return importlib.import_module(pkg + "." + name)

    if key == "qwen":
        src = (root / "tokenization_qwen.py").read_text(encoding="utf8")
        src = (
            src[: src.index("FONT_PATH =")]
            + "FONT_PATH = None\n"
            + src[src.index("PAT_STR =") :]
        )
        ns = types.ModuleType(pkg + ".tokenization_qwen")
        sys.modules[ns.__name__] = ns
        exec(compile(src, str(root / "tokenization_qwen.py"), "exec"), ns.__dict__)
        tok = ns.QWenTokenizer(vocab_file=str(root / "qwen.tiktoken"))
        make = module("qwen_generation_utils").make_context

        def prompt(text, template="raw"):
            if template == "list":
                query = tok.from_list_format([{"image": "i"}, {"text": text}])
            elif template == "raw":
                query = "<img>i</img>\n" + text
            else:
                raise ValueError(template)
            return make(
                tok,
                query,
                system="You are a helpful assistant.",
                chat_format="chatml",
            )[1]

        cls = module("modeling_qwen").QWenLMHeadModel
        stops = [tok.im_end_id, tok.im_start_id, tok.eod_id]
    else:
        tok = module("tokenization_chatglm").ChatGLM4Tokenizer.from_pretrained(
            str(root), local_files_only=True
        )

        def prompt(text):
            return (
                tok.get_prefix_tokens()
                + tok.build_single_message(
                    "user", "", text, message_prefix=[151339, 151329, 151340]
                )
                + [151337]
            )

        cls = module("modeling_chatglm").ChatGLMForConditionalGeneration
        stops = [151329, 151336, 151338]
        test = tok.apply_chat_template(
            [{"role": "user", "image": Image.new("RGB", (8, 8)), "content": "Hello"}],
            add_generation_prompt=True,
            tokenize=True,
            return_tensors="pt",
            return_dict=True,
        )
        if prompt("Hello") != test.input_ids[0].tolist():
            raise ValueError("GLM chat template changed")
    return cls, tok, prompt, stops


def split(im, rows=2, cols=3):
    w, h = im.size
    xs = [round(w * i / cols) for i in range(cols + 1)]
    ys = [round(h * i / rows) for i in range(rows + 1)]
    return [
        im.crop((xs[j], ys[i], xs[j + 1], ys[i + 1])).resize(
            (w, h), Image.Resampling.BICUBIC
        )
        for i in range(rows)
        for j in range(cols)
    ]


def choose(original, views):
    orig = filter_tokens(original.float())
    aug = torch.stack([filter_tokens(v.float()) for v in views])
    s = 100 * F.normalize(orig, dim=-1) @ F.normalize(aug.flatten(0, 1), dim=-1).T
    s = s.reshape(100, -1, 100).permute(0, 2, 1).contiguous().float()
    iw, tw = get_entropy_weight(s)
    ot, _ = optimal_transport(s, 100.0, iw, tw.float())
    k = int(ot.argmax())
    return aug[k].to(original.dtype), k


def paper_selection(original, views):
    """Equations 7–13. Retain the reduced original if no patch passes."""
    x = original.float()
    ids = torch.linalg.vector_norm(x - x.mean(0), dim=-1).topk(100).indices
    reduced = x[ids]
    cost = (
        1
        - F.normalize(reduced, dim=-1)
        @ F.normalize(views.float(), dim=-1).transpose(1, 2)
    ).clamp_min(0)
    kernel = (-cost / 0.05).exp()
    v = torch.ones_like(kernel[:, 0, :])
    for _ in range(50):
        u = (1 / cost.shape[1]) / (kernel @ v.unsqueeze(-1)).squeeze(-1).clamp_min(
            1e-30
        )
        v = (1 / cost.shape[2]) / (kernel.transpose(1, 2) @ u.unsqueeze(-1)).squeeze(
            -1
        ).clamp_min(1e-30)
    distances = (kernel * u.unsqueeze(-1) * v.unsqueeze(1) * cost).sum((1, 2))
    if not distances.isfinite().all():
        raise ValueError("Nonfinite OT distance")
    keep = (distances <= 0.06).nonzero().flatten()
    z = torch.cat((original[ids], views[keep].flatten(0, 1)))
    return z, dict(kept=keep.tolist(), distances=distances.tolist())


class Engine:
    def __init__(self, key, root, dtype, vision_batch):
        self.qwen = key == "qwen"
        cls, self.tok, self.prompt, self.stops = load_modules(key, root)
        self.dtype = getattr(torch, dtype)
        opts = (
            {"bf16": dtype == "bfloat16", "fp16": dtype == "float16"}
            if self.qwen
            else {"empty_init": False, "attn_implementation": "sdpa"}
        )
        self.model = cls.from_pretrained(
            str(root),
            local_files_only=True,
            torch_dtype=self.dtype,
            device_map={"": "cuda:0"},
            low_cpu_mem_usage=True,
            **opts
        ).eval()
        self.tr = self.model.transformer
        self.vision_batch = vision_batch
        if self.qwen:
            self.layers = self.tr.h
            self.head = self.model.lm_head
            self.vision = self.tr.visual.forward
            self.tr.visual.encode = lambda paths: self.original
            self.size = 448
        else:
            self.layers = self.tr.encoder.layers
            self.head = self.tr.output_layer
            self.vision = self.tr.vision.forward
            self.tr.vision.forward = lambda images: self.original
            self.size = 1120
        self.transform = transforms.Compose(
            [
                transforms.Resize(
                    (self.size, self.size),
                    interpolation=transforms.InterpolationMode.BICUBIC,
                ),
                transforms.ToTensor(),
                transforms.Normalize(
                    (0.48145466, 0.4578275, 0.40821073),
                    (0.26862954, 0.26130258, 0.27577711),
                ),
            ]
        )
        self.scales = {}
        self.cfg = None
        for i, layer in enumerate(self.layers):
            layer.register_forward_hook(self.gate(i))
            layer.mlp.register_forward_hook(self.inject(i))
            if self.qwen:
                a = layer.attn
                a._attn = self.wrap_qwen(i, a._attn)
            else:
                a = layer.self_attention.core_attention
                a.forward = self.wrap_glm(i, a.forward)

    def enabled(self, i):
        c = self.cfg
        return (
            c["rule"] != "paper"
            and c["method"] in ["air", "visaug"]
            and c["lo"] < i < c["hi"]
        )

    def bias(self, s, q, k):
        c = self.cfg
        a, b = self.span
        if c["rule"] == "multiply":
            s[..., a:b] *= c["enhance"]
            s[..., :a] *= c["suppress"]
        else:
            sim = F.normalize(q, dim=-1, eps=1e-6) @ F.normalize(
                k[:, :, a:b], dim=-1, eps=1e-6
            ).transpose(-1, -2)
            s[..., a:b] += math.log(c["enhance"]) * torch.sigmoid(6 * sim.relu())
            s[..., :a] += math.log(c["suppress"])

    def wrap_qwen(self, i, old):
        def call(q, k, v, causal, mask=None, head_mask=None):
            if not self.enabled(i):
                return old(q, k, v, causal, mask, head_mask)
            score = (q @ k.transpose(-1, -2)) / math.sqrt(v.shape[-1])
            first = self.span[1] if q.size(-2) > 1 else 0
            self.bias(score[:, :, first:], q[:, :, first:], k)
            if mask is not None:
                score += mask
            weights = score.softmax(-1).to(v.dtype)
            return (weights @ v).transpose(1, 2), weights

        return call

    def wrap_glm(self, i, old):
        def call(q, k, v, mask):
            if not self.enabled(i):
                return old(q, k, v, mask)
            if mask is not None:
                raise ValueError("Expected unpadded GLM input")
            n = q.size(-2)
            first = self.span[1] if n > 1 else 0
            query = q[:, :, first:]
            s = (query @ k.transpose(-1, -2)) / math.sqrt(k.size(-1))
            self.bias(s, query, k)
            if first:
                future = (
                    torch.arange(n, device=q.device)[None, :]
                    > torch.arange(first, n, device=q.device)[:, None]
                )
                s.masked_fill_(future, -torch.inf)
            y = s.softmax(-1, dtype=torch.float32).to(v.dtype) @ v
            if first:
                pre = F.scaled_dot_product_attention(
                    q[:, :, :first], k[:, :, :first], v[:, :, :first], is_causal=True
                )
                y = torch.cat((pre, y), dim=2)
            return y.transpose(1, 2).contiguous().flatten(2)

        return call

    def gate(self, i):
        def hook(layer, args, out):
            c = self.cfg
            if c["method"] not in ("air", "memvr") or not c["lo"] < i < c["hi"]:
                return
            h = out[0][:, -1]
            p = self.head(h).float().topk(10).values.softmax(-1)
            entropy = -(p * p.clamp_min(1.0e-30).log()).sum(-1) / math.log(10)
            self.trigger = (~self.fired) & (entropy > c["threshold"])
            self.fired |= self.trigger
            self.events[-1] += self.trigger.long() * (i + 1)

        return hook

    def inject(self, i):
        def hook(m, args, out):
            c = self.cfg
            if c["method"] not in ("air", "memvr") or not c["lo"] < i - 1 < c["hi"]:
                return
            if not self.trigger.any():
                return
            if i not in self.scales:
                w = m.w1 if self.qwen else m.dense_h_to_4h
                d = m.c_proj if self.qwen else w
                self.scales[i] = (w.weight.abs().mean(), d.weight.abs().mean())
            up, down = self.scales[i]
            ix = self.trigger.nonzero().flatten()
            if c["method"] == "memvr":
                z = self.original[ix]
            else:
                which = ix.tolist()
                for j in which:
                    p = self.paths[j]
                    if p not in self.selected:
                        if c["rule"] == "paper":
                            views = self.encode(split(self.images[p], 3, 4))
                            self.selected[p] = paper_selection(self.original[j], views)
                        else:
                            views = self.encode(split(self.images[p]))
                            self.selected[p] = choose(self.original[j], views)
                items = [self.selected[self.paths[j]][0] for j in which]
                if c["rule"] == "paper":
                    z = torch.nn.utils.rnn.pad_sequence(items, batch_first=True)
                else:
                    z = torch.stack(items)
            if c["method"] == "air" and c["rule"] == "paper":
                scale = (
                    torch.stack([t.abs().mean() for t in items])
                    .view(-1, 1, 1)
                    .clamp_min(1e-7)
                )
            else:
                scale = z.abs().mean((1, 2), keepdim=True).clamp_min(1e-7)
            w1 = z * (up / scale)
            w2 = z * (down / scale)
            extra = F.silu(args[0][ix] @ w1.transpose(1, 2)) @ w2
            y = out[ix]
            ratio = c["ratio"]
            norm = y.float().abs().mean(
                (1, 2), keepdim=True
            ) / extra.float().abs().mean((1, 2), keepdim=True).clamp_min(1e-12)
            out[ix] = y * (1 - ratio) + (extra.float() * norm).to(y.dtype) * ratio
            return out

        return hook

    def encode(self, ims):
        z = []
        for off in range(0, len(ims), self.vision_batch):
            x = torch.stack(
                [self.transform(im) for im in ims[off : off + self.vision_batch]]
            ).to("cuda", self.dtype)
            z.append(self.vision(x))
        return torch.cat(z)

    def prepare(self, images):
        self.images = images
        self.selected = {}
        self.noisy = {}
        self.features = dict(zip(images, self.encode(list(images.values()))))

    def generate(self, paths, tokens, cfg):
        self.cfg = cfg
        self.paths = paths
        self.original = torch.stack([self.features[p] for p in paths])
        vcd = cfg["method"] == "vcd"
        if vcd:
            for path in dict.fromkeys(paths):
                if path not in self.noisy:
                    seed = 42 + int(hashlib.sha256(path.encode()).hexdigest()[:8], 16)
                    with torch.random.fork_rng(devices=[]):
                        torch.random.default_generator.manual_seed(seed)
                        noisy = add_diffusion_noise(
                            self.transform(self.images[path]), 500
                        )
                    self.noisy[path] = self.vision(noisy[None].to("cuda", self.dtype))[
                        0
                    ]
            self.original = torch.cat(
                (self.original, torch.stack([self.noisy[p] for p in paths]))
            )
            torch.cuda.manual_seed(
                42
                + int(hashlib.sha256(str((paths, tokens)).encode()).hexdigest()[:8], 16)
            )
        self.events = []
        marker = 151857 if self.qwen else 151339
        begin = tokens[0].index(marker) + 1
        end = begin + (256 if self.qwen else 1600)
        if any(t.index(marker) + 1 != begin for t in tokens):
            raise ValueError("Unexpected image location")
        self.span = (begin, end)
        ids = torch.tensor(tokens, device="cuda")
        batch, length = ids.shape
        full = batch * 2 if vcd else batch
        done = torch.zeros(batch, device="cuda", dtype=torch.bool)
        stops = torch.tensor(self.stops, device="cuda")
        cache = None
        answers = []
        for step in range(cfg["cap"]):
            self.fired = torch.zeros_like(done)
            self.events.append(torch.zeros_like(done, dtype=torch.long))
            if vcd:
                ids = torch.cat((ids, ids))
            if self.qwen:
                kw = {
                    "attention_mask": torch.ones(
                        (full, length + step), device="cuda", dtype=torch.long
                    )
                }
            elif step == 0:
                kw = {"images": ids[:, :1]}
            else:
                kw = {
                    "position_ids": torch.full(
                        (full, 1), length + step - 1, dtype=torch.long, device="cuda"
                    )
                }
            out = self.tr(
                input_ids=ids,
                past_key_values=cache,
                use_cache=True,
                return_dict=True,
                **kw
            )
            cache = out.past_key_values
            logits = self.head(out.last_hidden_state[:, -1]).float()
            if not torch.isfinite(logits).all():
                raise RuntimeError("Non-finite output")
            if vcd:
                pos, neg = logits.chunk(2)
                contrast = (2 * pos - neg).masked_fill(
                    pos < pos.amax(-1, keepdim=True) + math.log(0.2), -torch.inf
                )
                nxt = torch.multinomial(contrast.softmax(-1), 1).squeeze(1)
            else:
                nxt = logits.argmax(-1)
            answers.append(nxt)
            done |= (nxt[:, None] == stops).any(-1)
            if done.all():
                break
            ids = nxt[:, None]
        preds = []
        for path, seq, events in zip(
            paths,
            torch.stack(answers, 1).tolist(),
            torch.stack(self.events, 1).tolist(),
        ):
            n = next((i for i, t in enumerate(seq) if t in self.stops), len(seq))
            text = self.tok.decode(seq[:n], skip_special_tokens=True).strip()
            preds.append(
                dict(
                    caption=text,
                    tokens=n,
                    first_injection=events[0],
                    triggers=sum(bool(e) for e in events[:n]),
                    patch=(
                        self.selected[path][1]
                        if path in self.selected
                        and cfg["method"] == "air"
                        and any(events[:n])
                        else None
                    ),
                )
            )
        return preds
