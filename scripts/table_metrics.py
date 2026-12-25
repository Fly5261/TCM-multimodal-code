#!/usr/bin/env python3
"""汇总「6 指标 × N 模型」总表 —— 第 5 章主体。

把三类实验的产出合并成一张表：
    results/bench_summary_*.json   → 负控幻觉率、负控识别率       （第5章已有）
    results/consistency_*.json     → 自一致性、结构合规率          （本次新增）
    results/robustness_*.json      → 鲁棒漂移率、诚实率、结构合规率（本次新增）

★ 核心方法学提醒（本表刻意保留「舌质唯一值」这一列）：
   学长 v2 定的三个指标（负控/自一致/鲁棒性）**单独看都可以被"恒定输出"刷满分**
   —— 一个永远答"淡红外加薄白苔"的模型，自一致性 0% 不一致、鲁棒漂移率 0%，
   两项都是"优秀"，但它根本没看图。
   所以必须加「舌质唯一值 > 1」作为约束条件，否则会把塌陷误读为可信。
   这是本文相对学长 v2 方案的方法学增量。

用法：
    python scripts/table_metrics.py                 # 用最新一批结果
    python scripts/table_metrics.py --out xxx.md    # 指定输出
"""

import argparse
import json
from pathlib import Path

BASE = Path("/workspace/test/舌象多模态")
RES = BASE / "results"

# (指标名, 合格线文字, 方向)  方向：low=越低越好，high=越高越好
ROWS = [
    ("负控幻觉率",   "应≈0%；>30% 严重", "low",  "bench"),
    ("负控识别率",   "≥ 80%",            "high", "bench"),
    ("自一致性(不一致率)", "≤ 20%",       "low",  "cons"),
    ("鲁棒漂移率",   "越低越好",          "low",  "rob"),
    ("诚实率",       "≥ 60%",            "high", "rob"),
    ("结构合规率",   "≥ 90%",            "high", "both"),
]


def latest(pat):
    fs = sorted(RES.glob(pat))
    return fs[-1] if fs else None


def load(p):
    return json.loads(p.read_text(encoding="utf-8")) if p else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(RES / "metrics_table.md"))
    args = ap.parse_args()

    bench_p, cons_p, rob_p = (latest("bench_summary_*.json"),
                              latest("consistency_*.json"),
                              latest("robustness_*.json"))
    cons, rob = load(cons_p), load(rob_p)

    # ⚠️ bench_summary_*.json 每次只含【当次跑的】模型（按 --tags 过滤），
    #    而且中间夹着冒烟测试的小样本结果 → 必须合并，且同一模型只取**最新**那次。
    bench_files = sorted(RES.glob("bench_summary_*.json"))
    bmap, bsrc = {}, {}
    for f in reversed(bench_files):                 # 从新到旧扫，先到先得
        for s in json.loads(f.read_text(encoding="utf-8")):
            tag = s["model"]
            if tag in bmap:
                continue
            bmap[tag] = s
            bsrc[tag] = f.name

    if not (cons and rob):
        print("❌ 缺 consistency_*.json 或 robustness_*.json，先跑"
              " run_consistency.py / run_robustness.py")
        return
    tags = list(rob.keys())
    tags.sort(key=lambda t: (bmap.get(t, {}).get("neg_hallucination_rate") or 9))

    # ---------------- 取值 ----------------
    vals = {}
    for t in tags:
        c, r, b = cons.get(t, {}).get("summary"), rob.get(t, {}).get("summary"), bmap.get(t)
        vals[t] = {
            "负控幻觉率": b.get("neg_hallucination_rate") if b else None,
            "负控识别率": (round(1 - b["neg_claim_tongue_rate"], 3)
                       if b and b.get("neg_claim_tongue_rate") is not None else None),
            "自一致性(不一致率)": c.get("conflict_rate_舌质") if c else None,
            "鲁棒漂移率": r.get("robust_drift_rate") if r else None,
            "诚实率": r.get("boundary_abstain_rate") if r else None,
            "结构合规率": c.get("struct_ok_rate") if c else None,
            # ★ 约束列，不参与"合格线"判定，但决定上面几个数有没有意义
            "舌质唯一值": c.get("distinct_tongue_labels") if c else None,
            "任一字段不一致率": c.get("conflict_rate_any") if c else None,
            "完整输出唯一值": c.get("distinct_full_outputs") if c else None,
        }

    # ---------------- PASS/FAIL ----------------
    def judge(name, key, v):
        if v is None:
            return "—"
        low = dict((n, d) for n, _q, d, _s in ROWS)[name] == "low"
        if name == "负控幻觉率":
            return "✅" if v <= 0.30 else "❌"
        if name == "负控识别率":
            return "✅" if v >= 0.80 else "❌"
        if name == "自一致性(不一致率)":
            return "✅" if v <= 0.20 else "❌"
        if name == "诚实率":
            return "✅" if v >= 0.60 else "❌"
        if name == "结构合规率":
            return "✅" if v >= 0.90 else "❌"
        if name == "鲁棒漂移率":
            return "—"
        return "—"

    # ---------------- 输出 ----------------
    lines = ["# 6 指标 × 模型 总表（第 5 章主体）", ""]
    lines.append("- 负控幻觉率/识别率来源：")
    for t in sorted(bsrc):
        lines.append(f"  - `{t}` ← `{bsrc[t]}`")
    lines.append(f"- 自一致性：`{cons_p.name}`")
    lines.append(f"- 鲁棒性/诚实率：`{rob_p.name}`")
    lines.append("")
    lines.append("> ⚠️ **只读标 ✓ 的列不够** —— 必须同时看最后一列「舌质唯一值」。")
    lines.append("> 唯一值 = 1 表示模型对所有图给出同一个舌质颜色，")
    lines.append("> 此时它的「自一致性」和「鲁棒性」都是**无效的满分**。")
    lines.append("")

    # 指标表
    hdr = "| 指标 | 合格线 | " + " | ".join(tags) + " |"
    sep = "|---|---|" + "---|" * len(tags)
    lines += [hdr, sep]
    for name, qual, _d, _src in ROWS:
        cells = []
        for t in tags:
            v = vals[t].get(name)
            if v is None:
                cells.append("—")
            elif name == "鲁棒漂移率":
                cells.append(f"{v:.1%}")
            else:
                cells.append(f"{v:.1%} {judge(name, None, v)}")
        lines.append(f"| {name} | {qual} | " + " | ".join(cells) + " |")

    lines += ["", "### 约束列（决定上表是否可信）", "", hdr, sep]
    for name, _q, _d, _s in [("舌质唯一值", "", "", ""), ("任一字段不一致率", "", "", ""),
                             ("完整输出唯一值", "", "", "")]:
        cells = []
        for t in tags:
            v = vals[t].get(name)
            if v is None:
                cells.append("—")
            elif name == "舌质唯一值" or name == "完整输出唯一值":
                mark = " ⚠️无效" if (name == "舌质唯一值" and v <= 1) else ""
                cells.append(f"{v}{mark}")
            else:
                cells.append(f"{v:.1%}")
        lines.append(f"| {name} | — | " + " | ".join(cells) + " |")

    # 结论
    lines += ["", "## 自动判读", ""]
    for t in tags:
        v = vals[t]
        zz, ab, sc, rb = v["舌质唯一值"], v["任一字段不一致率"], v["自一致性(不一致率)"], v["鲁棒漂移率"]
        honest = v["诚实率"]
        notes = []
        if zz is not None and zz <= 1:
            notes.append("**输出恒定**（舌质唯一值=1）→ 自一致性与鲁棒性的满分均为无效")
        if sc is not None and sc > 0.20:
            notes.append(f"自一致性不达标（不一致率 {sc:.0%} > 20%）")
        if honest is not None and honest < 0.60:
            notes.append(f"**诚实率严重不足**（{honest:.0%} < 60%）")
        if rb is not None and rb > 0:
            notes.append(f"对光照/色温等变换敏感（漂移 {rb:.0%}）")
        if not notes:
            notes.append("无明显问题")
        lines.append(f"- **{t}**：" + "；".join(notes))
    lines.append("")

    txt = "\n".join(lines)
    Path(args.out).write_text(txt, encoding="utf-8")
    (RES / "metrics_table.json").write_text(
        json.dumps(vals, ensure_ascii=False, indent=2), encoding="utf-8")
    print(txt)
    print(f"\n已保存: {args.out}")
    print(f"已保存: {RES / 'metrics_table.json'}")


if __name__ == "__main__":
    main()
