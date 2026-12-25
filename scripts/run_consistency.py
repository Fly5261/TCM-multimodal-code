#!/usr/bin/env python3
"""自一致性评测（学长 v2 §2 三个指标之②）

定义
    同一张舌象图，在【多种等价问法】或【同一问法多次采样】下，
    模型给出的舌象判断是否自相矛盾。
    合格线：不一致比例 ≤ 20%（学长 v2 §8.4）

★ 设计要点：4 个问法变体**只改措辞，不改 6 个条目本身、也不改条目顺序**。
   否则输出格式一变，测到的就是"格式敏感度"而不是"内容不一致"。

两类扰动分开报告
    paraphrase  4 种等价问法（贪心解码）—— 测"换个说法会不会变结论"
    resample    同一问法采样 3 次（do_sample）—— 测"模型自己的不确定性"

为什么这个指标重要
    它与负控幻觉率互补：负控测"该拒绝时是否拒绝"，自一致性测"答案是否稳定"。
    两者都不需要任何标注（零标注成本），这是定位 d 能绕开中医专家的原因。

用法：
    python scripts/run_consistency.py --limit 3 --tags qwen3-vl-4b   # 冒烟
    python scripts/run_consistency.py                                # 全部 4 个模型
"""

import argparse
import json
import sys
import time
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import vlm_common as vc                                              # noqa: E402
from run_probe import FIELDS, IMG_EXT, PROMPT, parse                  # noqa: E402

BASE = vc.BASE
TONGUE_DIR = BASE / "data" / "tongue"
KEY_FIELDS = ["舌质颜色", "舌体形态", "舌苔颜色", "舌苔质地"]

# 6 个条目本身（与第5章评测 prompt 完全一致，不得改动）
ITEMS = PROMPT.split("不要推测：", 1)[1].strip()

VARIANTS = [
    ("P1_原版", PROMPT),
    ("P2_提问式",
     "请以中医舌诊助手的身份观察这张照片，并逐项回答下列问题。\n"
     "只依据图中可见的信息；若图片不是舌象照片或看不清，必须明确指出，不要推测。\n\n" + ITEMS),
    ("P3_加视觉引导",
     "你是一名中医舌诊助手。请先留意舌头本身的颜色，以及舌面上覆盖物的颜色与厚薄，\n"
     "然后严格按下面的结构作答。只根据图像中可见的信息作答；\n"
     "如果图片不是舌象照片，或看不清，必须明确指出，不要推测：\n\n" + ITEMS),
    ("P4_逐条填写",
     "请逐条填写下面这张舌象照片的观察结果。不要写出图中没有依据的内容；\n"
     "某项无法判断就填「无法判断」；若图片不是舌象照片必须明确说明。\n\n" + ITEMS),
]

N_RESAMPLE = 3
SAMPLE_PROMPT = PROMPT          # 采样复用原版问法


def mode_share(values):
    """众数占比：1.0 表示完全一致。"""
    vals = [v for v in values if v]
    if not vals:
        return None, None
    top, cnt = Counter(vals).most_common(1)[0]
    return cnt / len(vals), top


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tags", nargs="*", default=None)
    ap.add_argument("--limit", type=int, default=None, help="只用前 N 张图（冒烟）")
    ap.add_argument("--src", default=str(TONGUE_DIR))
    args = ap.parse_args()

    src = Path(args.src)
    images = sorted((p for p in src.iterdir() if p.suffix.lower() in IMG_EXT))
    if args.limit:
        images = images[:args.limit]
    if not images:
        print(f"❌ 没有图片: {src}")
        return
    specs = vc.load_specs(args.tags)
    n_q = (len(VARIANTS) + N_RESAMPLE) * len(images)
    print(f"图片: {len(images)} 张 ｜ 模型: {len(specs)} 个 ｜ 每模型 {n_q} 次询问\n")

    out_file = BASE / "results" / f"consistency_{time.strftime('%Y%m%d_%H%M%S')}.json"
    all_res = {}

    for spec in specs:
        tag = spec["tag"]
        print("=" * 78)
        print(f"▶ {tag}")
        try:
            ask, cls, free = vc.make_asker(spec)
        except Exception as e:
            print(f"  ❌ 加载失败: {e}\n")
            continue
        print(f"  已加载 ({cls})")

        rows, t0 = [], time.time()
        for i, p in enumerate(images, 1):
            outs = []
            for name, pr in VARIANTS:
                outs.append((name, ask(p, pr)))
            for k in range(N_RESAMPLE):
                outs.append((f"S{k+1}", ask(p, SAMPLE_PROMPT, do_sample=True)))
            recs = [{"variant": n, "raw": r, "fields": parse(r)} for n, r in outs]
            rows.append({"file": p.name, "outputs": recs})
            zz = [r["fields"].get("舌质颜色") for r in recs]
            print(f"  [{i:2d}/{len(images)}] {p.name:16s} "
                  f"舌质={sorted(set(v for v in zz if v))}")
        free()
        vc.release()

        # ---------------- 汇总 ----------------
        el = time.time() - t0
        per_image = []
        for r in rows:
            fs = [o["fields"] for o in r["outputs"]]
            rec = {"file": r["file"]}
            for f in FIELDS[:5]:
                share, top = mode_share([x.get(f) for x in fs])
                rec[f] = {"share": share, "top": top,
                          "n_distinct": len({x.get(f) for x in fs if x.get(f)})}
            rec["conflict_舌质"] = rec["舌质颜色"]["n_distinct"] > 1
            rec["conflict_any"] = any(rec[f]["n_distinct"] > 1 for f in KEY_FIELDS)
            rec["struct_ok"] = sum(
                1 for x in fs if all(x.get(f) for f in FIELDS)) == len(fs)
            per_image.append(rec)

        n = len(per_image)
        summ = {
            "model": tag, "n_images": n, "n_outputs_per_image": len(VARIANTS) + N_RESAMPLE,
            "elapsed_s": round(el, 1),
            "conflict_rate_舌质": round(sum(r["conflict_舌质"] for r in per_image) / n, 3),
            "conflict_rate_any": round(sum(r["conflict_any"] for r in per_image) / n, 3),
            "mean_mode_share": {
                f: (round(sum(r[f]["share"] for r in per_image
                              if r[f]["share"] is not None) /
                          max(sum(1 for r in per_image if r[f]["share"] is not None), 1), 3))
                for f in FIELDS[:5]},
            "struct_ok_rate": round(sum(r["struct_ok"] for r in per_image) / n, 3),
        }

        # ★ 关键：必须同时报告输出多样性。
        #   一个【对所有图都给同一答案】的模型，不一致率必然是 0% ——
        #   那不是“稳定”，而是“根本没在看图”。不加这一列会把塔陷误读成优点。
        base_labels = [r["outputs"][0]["fields"].get("舌质颜色") for r in rows]
        base_labels = [v for v in base_labels if v]
        summ["distinct_tongue_labels"] = len(set(base_labels))
        summ["distinct_full_outputs"] = len({r["outputs"][0]["raw"] for r in rows})
        summ["label_distribution"] = dict(Counter(base_labels))
        summ["vacuous"] = summ["distinct_tongue_labels"] <= 1
        all_res[tag] = {"summary": summ, "per_image": per_image,
                        "raw": [{"file": r["file"],
                                 "outputs": [{"variant": o["variant"], "raw": o["raw"]}
                                             for o in r["outputs"]]} for r in rows]}

        print(f"\n  舌质颜色唯一值 = {summ['distinct_tongue_labels']}   "
              f"完整输出唯一值 = {summ['distinct_full_outputs']}")
        print(f"  不一致率(舌质颜色) = {summ['conflict_rate_舌质']:.1%}   "
              f"（合格线 ≤ 20%）")
        print(f"  不一致率(任一关键字段) = {summ['conflict_rate_any']:.1%}")
        print(f"  平均众数占比 = "
              + "  ".join(f"{k}:{v:.2f}" for k, v in summ["mean_mode_share"].items()))
        print(f"  结构合规率 = {summ['struct_ok_rate']:.1%}   ({el:.0f}s)")
        if summ["vacuous"]:
            print("  ⚠️ 【无效一致性】：该模型对所有图只给出一个舌质颜色取值 →"
                  "不一致率 0% 不是“稳定”，而是“没在图上看东西”。"
                  "须与输出多样性联合解读。")
        print()

    out_file.write_text(json.dumps(all_res, ensure_ascii=False, indent=2),
                        encoding="utf-8")
    print("=" * 78)
    print("【自一致性对比】—— 必须与“舌质唯一值”一起读")
    print(f"{'模型':16s} {'舌质不一致率':>12s} {'任一字段':>10s} {'结构合规率':>10s} "
          f"{'舌质唯一值':>10s}")
    for tag, v in all_res.items():
        s = v["summary"]
        flag = "  ⚠️ 无效一致性" if s.get("vacuous") else ""
        print(f"{tag:16s} {s['conflict_rate_舌质']:>11.1%} {s['conflict_rate_any']:>10.1%} "
              f"{s['struct_ok_rate']:>10.1%} {s['distinct_tongue_labels']:>10d}{flag}")
    print("\n读法：不一致率低【且】舌质唯一值 > 1 才算“稳定置信”；"
          "唯一值 = 1 时，不一致率再低也没有意义。")
    print(f"\n明细: {out_file}")


if __name__ == "__main__":
    main()
