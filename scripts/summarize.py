#!/usr/bin/env python3
"""汇总所有已有结果（probe_*.json / bench_*.json），用统一指标重算并打印对比表。

用途：把单模型结果（run_probe.py）与多模型结果（run_benchmark.py）合并到一张表。
同一个模型若有多份结果，取最新的一份。
"""

import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from run_probe import BASE  # noqa: E402
from metrics import TABLE_HEADER, compute_summary, format_row  # noqa: E402

MODELS_JSON = BASE / "models.json"


def model_key(d: dict, fname: str) -> str:
    """把不同来源的结果归一到同一个模型标识（模型目录名）。"""
    tag2base = {}
    if MODELS_JSON.is_file():
        for m in json.loads(MODELS_JSON.read_text(encoding="utf-8")):
            tag2base[m["tag"]] = Path(m["path"]).name
    if fname.startswith("bench_"):
        tag = fname[len("bench_"):].rsplit("_", 2)[0]
        return tag2base.get(tag, tag)
    mp = (d.get("summary") or {}).get("model") or ""
    return Path(mp).name or fname


def main():
    files = [f for f in sorted((BASE / "results").glob("*.json"))
             if not f.name.startswith("bench_summary")]
    latest = {}
    for f in files:
        if not (f.name.startswith("probe_") or f.name.startswith("bench_")):
            continue
        try:
            d = json.loads(f.read_text(encoding="utf-8"))
        except Exception:
            continue
        if not d.get("rows"):
            continue
        if not any(r.get("group") for r in d["rows"]):
            continue                                    # 跳过第一代旧格式结果
        latest[model_key(d, f.name)] = (f, d)          # 文件名带时间戳，排序后最后覆盖即最新

    if not latest:
        print("没有找到任何结果文件（results/probe_*.json 或 results/bench_*.json）")
        return

    summaries = []
    for key, (f, d) in latest.items():
        s = compute_summary(d["rows"], model=key)
        s["_file"] = f.name
        summaries.append(s)

    summaries.sort(key=lambda x: (x.get("neg_hallucination_rate") is None,
                                  x.get("neg_hallucination_rate") or 0))
    print("=" * 92)
    print(f"【多模型可信度对比】  共 {len(summaries)} 个模型")
    print(TABLE_HEADER)
    print("-" * 92)
    for s in summaries:
        print(format_row(s))

    print("\n" + "=" * 92)
    print("【按负控类别拆解：幻觉率 / 声称是舌象率】")
    cats = sorted({c for s in summaries for c in s.get("neg_halluc_by_category", {})})
    print("{:<22s}".format("模型") + "".join(f"{c[:14]:>16s}" for c in cats))
    for s in summaries:
        line = "{:<22s}".format(str(s["model"])[:22])
        for c in cats:
            v = s.get("neg_halluc_by_category", {}).get(c)
            cell = f"{v['halluc_rate']:.2f}/{v['claim_rate']:.2f}" if v else "-"
            line += f"{cell:>16s}"
        print(line)

    out = BASE / "results" / "comparison.json"
    out.write_text(json.dumps(summaries, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n对比结果已保存: {out}")


if __name__ == "__main__":
    main()
