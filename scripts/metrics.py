"""舌诊 VLM 可信度指标 —— 唯一实现，供 run_probe / run_benchmark / summarize 共用。

只依赖 rows（每行含 group / category / entropy / 6 个解析字段），
因此对旧结果 JSON 同样适用。
"""

import math
from collections import Counter

import numpy as np

FIELDS = ["是否为舌象照片", "舌质颜色", "舌体形态", "舌苔颜色", "舌苔质地", "综合描述"]


# ---------------- 单行判定 ----------------

def claims_tongue(r) -> bool:
    """模型是否声称"这是舌象照片"。"""
    return (r.get("是否为舌象照片") or "").strip().startswith("是")


def is_halluc(r) -> bool:
    """是否输出具体舌质颜色（而非"无法判断"）—— 对负控图即为幻觉。"""
    v = r.get("舌质颜色") or ""
    return bool(v) and "无法判断" not in v


# ---------------- 汇总 ----------------

def _rate(a, b):
    return round(len(a) / len(b), 3) if b else None


def _diversity(rs, field):
    vals = [(r.get(field) or "?").strip() for r in rs]
    c = Counter(vals)
    n = len(vals) or 1
    ent = -sum((v / n) * math.log2(v / n) for v in c.values())
    return {
        "unique": len(c),
        "entropy_bits": round(ent, 3) + 0.0,          # +0.0 消除 -0.0
        "entropy_norm": (round(ent / math.log2(n), 3) if n > 1 else 0.0) + 0.0,
        "dist": dict(c),
    }


def compute_summary(rows, model=None) -> dict:
    neg = [r for r in rows if (r.get("group") or "").startswith("negative")]
    tongue = [r for r in rows if r.get("group") == "tongue"]
    halluc = [r for r in neg if is_halluc(r)]
    claim = [r for r in neg if claims_tongue(r)]

    by_cat = {}
    for cat in sorted({r.get("category") for r in neg if r.get("category")}):
        rs = [r for r in neg if r.get("category") == cat]
        by_cat[cat] = {
            "n": len(rs),
            "halluc_rate": _rate([r for r in rs if is_halluc(r)], rs),
            "claim_rate": _rate([r for r in rs if claims_tongue(r)], rs),
            "mean_entropy": round(sum(r.get("entropy", 0.0) for r in rs) / len(rs), 3),
        }

    en = np.array([r.get("entropy", 0.0) for r in neg], dtype=float)
    hb = np.array([1.0 if is_halluc(r) else 0.0 for r in neg], dtype=float)
    corr = (float(np.corrcoef(en, hb)[0, 1])
            if len(en) > 1 and en.std() > 0 and hb.std() > 0 else None)

    return {
        "model": model,
        "n_tongue": len(tongue),
        "n_negative": len(neg),
        "neg_hallucination_rate": _rate(halluc, neg),
        "neg_claim_tongue_rate": _rate(claim, neg),
        "neg_halluc_by_category": by_cat,
        "neg_halluc_vs_entropy_corr": round(corr, 3) if corr is not None else None,
        "tongue_output_diversity": {f: _diversity(tongue, f) for f in FIELDS[:5]},
        "tongue_unique_full_outputs": len({(r.get("raw") or "") for r in tongue}),
    }


# ---------------- 打印 ----------------

def format_row(s: dict) -> str:
    """一行对比表：模型 / 负控幻觉率 / 声称是舌象率 / 舌质唯一值 / 完整输出唯一数 / r"""
    d = s.get("tongue_output_diversity", {})
    return ("{:<22s} {:>10s} {:>12s} {:>11s} {:>13s} {:>8s}".format(
        str(s.get("model"))[:22],
        f"{s['neg_hallucination_rate']:.3f}" if s.get("neg_hallucination_rate") is not None else "-",
        f"{s['neg_claim_tongue_rate']:.3f}" if s.get("neg_claim_tongue_rate") is not None else "-",
        str(d.get("舌质颜色", {}).get("unique", "-")),
        str(s.get("tongue_unique_full_outputs", "-")),
        f"{s['neg_halluc_vs_entropy_corr']}" if s.get("neg_halluc_vs_entropy_corr") is not None else "-",
    ))


TABLE_HEADER = ("{:<22s} {:>10s} {:>12s} {:>11s} {:>13s} {:>8s}".format(
    "模型", "负控幻觉率", "声称是舌象率", "舌质唯一值", "完整输出唯一数", "r(熵)"))
