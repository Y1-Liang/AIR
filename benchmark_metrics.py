"""Metric order for the benchmark evaluators."""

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
