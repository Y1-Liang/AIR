"""Published LLaVA scores and metric order for benchmark reports."""

TARGETS = {
    "chair": [18.4, 5.7],
    "coco": [89, 88.2, 87.1, 86.4, 83.9, 83.6],
    "aokvqa": [89.2, 88.9, 84.4, 84.7, 78, 79.7],
    "gqa": [89.7, 89.5, 83, 83.8, 80.4, 81.7],
    "mme": [638.3, 190, 155, 123.3, 170, 372.5],
    "mmbench": [64.7],
}


def vector(m):
    t = m["task"]
    if t == "chair":
        return [m["CHAIRs"], m["CHAIRi"]]
    if t == "mme":
        return [
            m[k]
            for k in ["hall", "existence", "count", "position", "color", "cognition"]
        ]
    if t == "mmbench":
        return [m["circular"]]
    return [
        m[s][k]
        for s in ["random", "popular", "adversarial"]
        for k in ["accuracy", "f1"]
    ]
