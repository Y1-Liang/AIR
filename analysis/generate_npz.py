"""在本机 CUDA GPU 上用 LLaVA-1.5-7B 从原画生成 figure_b.npz。"""
import argparse
import json
import re
from contextlib import ExitStack
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.nn.functional import normalize, pad
from transformers import AutoProcessor, LlavaForConditionalGeneration

DATA = Path(__file__).resolve().parent / "data"
MAX_TOKENS = 48
PROMPT = "USER: <image>\nWhat are the animals in the painting and what are they doing? ASSISTANT:"
ANIMALS = ("bear|teddy", "cat|kitten|kitty|feline", "rabbit|bunny|bunnies|hare")


def parse_answer(tokenizer, ids):
    """按字符区间找到动物名对应的词元。"""
    if tokenizer.eos_token_id in ids:
        ids = ids[:ids.index(tokenizer.eos_token_id)]
    parts = [tokenizer.decode(ids[:i], skip_special_tokens=True) for i in range(len(ids) + 1)]
    text, ends = parts[-1], list(map(len, parts))

    def positions(names):
        matches = re.finditer(rf"\b(?:{names})(?:e?s)?\b", text.lower())
        return sorted({i for m in matches for i in range(len(ids))
                       if ends[i] < m.end() and ends[i+1] > m.start()})

    hits = [positions(names) for names in ANIMALS]
    if not any(hits):
        raise ValueError(f"回答中未匹配到目标动物：{text}")
    return dict(text=text, token_ids=ids, hits=hits)


def measure(model, inputs, answer):
    """重放回答，比较每层 FFN 输入与第一层入口的 576 个视觉向量。"""
    # 位置 0 是最后一个提示词，回答从位置 1 开始。
    ids = inputs.input_ids.new_tensor([answer["token_ids"]])
    mask = torch.arange(MAX_TOKENS, device="cuda")[None] < ids.size(1)
    ids = pad(ids, (0, MAX_TOKENS - ids.size(1)))
    groups = [g for g in answer["hits"] if g]
    weights = torch.zeros(1, 2, MAX_TOKENS + 1, device="cuda")  # 保持原矩阵形状以复现浮点结果
    for group in groups:
        weights[0, 0, torch.tensor(group, device="cuda") + 1] += 1 / len(groups) / len(group)

    text = []

    def collect(_module, args):
        hidden = args[0][:, -(MAX_TOKENS + 1):].float()
        text.append(weights @ normalize(hidden, dim=-1))

    with ExitStack() as hooks:
        for layer in model.model.language_model.layers:
            hooks.enter_context(layer.mlp.register_forward_pre_hook(collect))
        out = model.model(input_ids=torch.cat([inputs.input_ids, ids], 1), pixel_values=inputs.pixel_values,
                          attention_mask=torch.cat([inputs.attention_mask, mask], 1), use_cache=False)
    visual = normalize(out.image_hidden_states.reshape(1, 576, -1).float(), dim=-1).transpose(1, 2)
    return torch.stack([(h @ visual)[0, 0] for h in text]).cpu().numpy()


@torch.no_grad()
def generate(model_path, output):
    proc = AutoProcessor.from_pretrained(model_path, local_files_only=True)
    model = LlavaForConditionalGeneration.from_pretrained(
        model_path, local_files_only=True, dtype=torch.float16, attn_implementation="sdpa"
    ).eval().cuda()
    image = Image.open(DATA / "painting.jpeg").convert("RGB")
    bg = tuple(int(255 * v) for v in proc.image_processor.image_mean)
    answers, scores = [], []
    sampling = dict(do_sample=True, temperature=0.7, top_p=0.9, top_k=0)

    def run(side, x, y, seed=None):
        canvas = Image.new("RGB", (side, side), bg)
        canvas.paste(image, (x, y))
        inputs = proc(images=[canvas], text=[PROMPT], return_tensors="pt").to("cuda", torch.float16)
        if seed is not None:
            torch.manual_seed(seed)
        opts = sampling if seed is not None else {"do_sample": False}
        tokens = model.generate(**inputs, max_new_tokens=MAX_TOKENS, **opts)
        answer = parse_answer(proc.tokenizer, tokens[0, inputs.input_ids.size(1):].tolist())
        answers.append(dict(answer, seed=seed, geometry=[side, x, y]))
        scores.append(measure(model, inputs, answer))

    w, h = image.size
    side = max(w, h)
    x, y = (side - w) // 2, (side - h) // 2
    run(side, x, y)  # 居中原画，贪心解码，作为胜率参照
    margin, jitter = 36, 34  # 采样时每边额外留白 36 像素，随机平移最多 34 像素
    for seed in range(320, 384):
        dx, dy = np.random.default_rng(seed).integers(-jitter, jitter + 1, 2).tolist()
        run(side + 2 * margin, x + margin + dx, y + margin + dy, seed)

    config = dict(prompt=PROMPT, max_new_tokens=MAX_TOKENS, sampling=sampling)
    output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(output, animal=np.stack(scores), image_size=image.size,
                        answers=json.dumps(answers), config=json.dumps(config))
    print(output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, help="本机模型目录，含权重、处理器和分词器")
    parser.add_argument("--output", type=Path, default=DATA / "figure_b.npz")
    args = parser.parse_args()
    generate(args.model, args.output)
