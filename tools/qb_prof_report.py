"""Summarize qb_prof per-op times from runs/day1_l*/results.json into op families (12-18 day-1 test)."""
import json
import sys
from collections import defaultdict


def family(name: str) -> str:
    n = name.split("/")[-1].lower()
    inside_attn = name.startswith("attn/")
    if any(k in n for k in ("all_gather", "reduce_scatter", "all_reduce", "all_to_all", "all_broadcast", "ccl", "send_async", "recv_async", "point_to_point")):
        return "matmul+collective (fused)" if "matmul" in n else "collectives (chip-to-chip)"
    if "scaled_dot_product" in n or "sdpa" in n or "flash" in n:
        return "attention math"
    if inside_attn:
        return "attention copies (slice/concat)"
    if "matmul" in n or n in ("linear",) or n.endswith(".linear") or "minimal_matmul" in n:
        return "matmuls"
    if "norm" in n:
        return "norms"
    if any(k in n for k in ("reshape", "permute", "transpose", "slice", "concat", "to_layout", "typecast", "pad", "clone", "to_memory_config",
                            "tilize", "untilize", "repeat", "split", "view", "squeeze", "copy", "from_torch", "to_torch", "to_device", "from_device", "fill", "zeros", "ones", "full", "move", "chunk")):
        return "data movement (reshape/copy/layout)"
    if any(k in n for k in ("add", "mul", "sub", "div", "gelu", "silu", "sigmoid", "exp", "rotary", "rope", "where", "neg", "rsqrt", "sqrt", "pow", "addcmul", "clamp", "tanh", "softmax", "lerp", "abs", "sum", "mean")):
        return "vector math (adds, gates, rope)"
    return "other"


def summarize(path):
    d = json.load(open(path))
    rows = [r for r in d["rows"] if r.get("prof")]
    plain = [r for r in d["rows"] if not r.get("prof") and not r["cold"]]
    out = {"placement": d.get("placement"), "plain_warm_s": [round(r["request_seconds"], 1) for r in plain],
           "plain_stages": [{k: round(v, 1) for k, v in r["stages_seconds"].items()} for r in plain]}
    if not rows:
        return out
    r = rows[0]
    out["profiled_request_s"] = round(r["request_seconds"], 1)
    for phase, ops in r["prof"].items():
        fam, top = defaultdict(float), []
        calls = 0
        for name, (secs, n) in ops.items():
            fam[family(name)] += secs
            calls += n
            top.append((secs, n, name))
        tot = sum(fam.values())
        out[phase] = {"total_s": round(tot, 1), "op_calls": calls,
                      "families": {k: [round(v, 1), round(100 * v / tot, 1)] for k, v in sorted(fam.items(), key=lambda x: -x[1])},
                      "top_ops": [[round(s, 2), n, nm] for s, n, nm in sorted(top, reverse=True)[:14]]}
    return out


if __name__ == "__main__":
    for p in sys.argv[1:]:
        print(p)
        print(json.dumps(summarize(p), indent=1))
