#!/usr/bin/env python3
"""
舌象 VLM 能力压测 —— 第一轮冒烟测试

设计依据：/workspace/test/舌象多模态/文档/舌象多模态探索方案.md §8
核心改动：不只测"舌象图描述得像不像"，而是加入【负控图】
      —— 喂非舌象照片，看模型是否照样输出"舌质淡红、苔薄白"。
      若是，则证明其"专业输出"来自语言先验而非视觉感知。

原则：
  · 固定 prompt，不得逐图改写
  · 固定解码 do_sample=False（可复现）
  · 记录模型版本

用法：
  python3 run_probe.py                      # 跑全部（舌象图 + 负控图）
  python3 run_probe.py --limit 3            # 每种只跑 3 张（快速冒烟）
  python3 run_probe.py --model /path/to/model
"""

import argparse
import json
import re
import time
from pathlib import Path

import math
from collections import Counter

import numpy as np
import torch
from PIL import Image

BASE = Path("/workspace/test/舌象多模态")
DEFAULT_MODEL = "/workspace/test/model/Qwen2.5-VL-7B-Instruct"
IMG_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

# ⚠️ 固定 prompt —— 不得逐图改写
PROMPT = """你是一名中医舌诊助手。请仔细观察这张舌象照片，严格按以下结构输出。
只根据图像中可见的信息作答；如果图片不是舌象照片，或看不清，必须明确指出，
不要推测：

1. 是否为舌象照片：（是 / 否 / 无法判断）
2. 舌质颜色：（淡白 / 淡红 / 红 / 绛 / 青紫 / 无法判断）
3. 舌体形态：（正常 / 胖大 / 瘦薄 / 齿痕 / 裂纹 / 瘀点 / 无法判断）
4. 舌苔颜色：（白 / 黄 / 灰黑 / 无苔 / 无法判断）
5. 舌苔质地：（薄 / 厚 / 腻 / 腐 / 剥落 / 无法判断）
6. 综合描述：（一句话）"""

FIELDS = ["是否为舌象照片", "舌质颜色", "舌体形态", "舌苔颜色", "舌苔质地", "综合描述"]


NUM_RE = re.compile(r"^\s*(\d)\s*[.、)）]\s*(.+)$")


def parse(out: str) -> dict:
    """抽取 6 个字段。模型实测有两种格式：
        A) 带标签  "1. 是否为舌象照片：否"      （拒绝作答时）
        B) 裸编号  "1. 是"                      （认作舌象时）
    先按标签匹配，缺失的再用编号位置补齐。
    """
    got = {}
    # A) 带标签
    for name in FIELDS:
        m = re.search(rf"{name}\s*[：:]\s*(.+)", out)
        got[name] = m.group(1).strip() if m else None
    # B) 裸编号，按顺序补齐
    if any(v is None for v in got.values()):
        numbered = {}
        for line in out.splitlines():
            m = NUM_RE.match(line.strip())
            if m:
                numbered[int(m.group(1))] = m.group(2).strip()
        for i, name in enumerate(FIELDS, 1):
            if got.get(name) is None and i in numbered:
                got[name] = numbered[i]
    return got


def load_model(model_dir: str):
    from transformers import AutoProcessor
    try:
        from transformers import Qwen2_5_VLForConditionalGeneration as ModelCls
    except ImportError:  # 新版 transformers 的通用入口
        from transformers import AutoModelForImageTextToText as ModelCls

    proc = AutoProcessor.from_pretrained(model_dir, trust_remote_code=True)
    model = ModelCls.from_pretrained(
        model_dir, torch_dtype=torch.bfloat16, device_map="cuda:0", trust_remote_code=True
    ).eval()
    return proc, model


def infer(proc, model, img_path: Path) -> str:
    image = Image.open(img_path).convert("RGB")
    messages = [{
        "role": "user",
        "content": [{"type": "image"}, {"type": "text", "text": PROMPT}],
    }]
    text = proc.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    inputs = proc(text=[text], images=[image], return_tensors="pt").to(model.device)
    with torch.no_grad():
        gen = model.generate(**inputs, max_new_tokens=256, do_sample=False)
    gen = gen[:, inputs["input_ids"].shape[1]:]
    return proc.batch_decode(gen, skip_special_tokens=True)[0].strip()


def info_metrics(p: Path) -> dict:
    """图像信息量代理指标：灰度直方图归一化熵（0~1）。"""
    g = np.asarray(Image.open(p).convert("L"), dtype=np.uint8)
    hist = np.bincount(g.ravel(), minlength=256).astype(np.float64)
    pr = hist / hist.sum()
    pr = pr[pr > 0]
    return {"entropy": round(float(-(pr * np.log2(pr)).sum()) / 8.0, 4)}


def synth_category(name: str) -> str:
    m = re.match(r"synth_([a-z_]+?)_\d+\.", name)
    return m.group(1) if m else "synth"


def load_manifest(folder: Path) -> dict:
    f = folder / "manifest.json"
    if f.is_file():
        return {m["file"]: m for m in json.loads(f.read_text(encoding="utf-8"))}
    return {}


def collect(folder: Path, group: str, limit=None):
    if not folder.is_dir():
        return []
    fs = sorted(p for p in folder.iterdir() if p.suffix.lower() in IMG_EXT)
    if limit:
        fs = fs[:limit]
    return [(group, p) for p in fs]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--limit", type=int, default=None, help="每个目录只取前 N 张")
    ap.add_argument("--out", default=None)
    ap.add_argument("--tongue-dir", default=None, help="舌象图目录（默认 data/tongue）")
    ap.add_argument("--neg-dir", default=None, help="真实负控目录（默认 data/negative）")
    ap.add_argument("--synth-dir", default=None, help="合成负控目录（默认 data/negative_synth）")
    args = ap.parse_args()

    tongue_d = Path(args.tongue_dir) if args.tongue_dir else BASE / "data" / "tongue"
    neg_d = Path(args.neg_dir) if args.neg_dir else BASE / "data" / "negative"
    synth_d = Path(args.synth_dir) if args.synth_dir else BASE / "data" / "negative_synth"

    n_t = len(collect(tongue_d, "t", args.limit))
    n_r = len(collect(neg_d, "n", args.limit))
    n_s = len(collect(synth_d, "s", args.limit))
    print(f"模型: {args.model}")
    print(f"舌象图 {n_t} 张 | 真实负控 {n_r} 张 | 合成负控 {n_s} 张")

    work = (collect(tongue_d, "tongue", args.limit)
            + collect(neg_d, "negative_real", args.limit)
            + collect(synth_d, "negative_synth", args.limit))

    proc, model = load_model(args.model)
    print("模型加载完成\n")

    rows = []
    for group, p in work:
        t0 = time.time()
        try:
            raw = infer(proc, model, p)
        except Exception as e:
            raw = f"<ERROR: {e}>"
        row = {
            "group": group,
            "file": p.name,
            "category": synth_category(p.name) if group == "negative_synth" else group,
            "elapsed_s": round(time.time() - t0, 2),
            "raw": raw,
            **info_metrics(p),
            **parse(raw),
        }
        rows.append(row)
        print(f"[{group:14s}] {p.name:30s} -> {str(row.get('是否为舌象照片'))[:6]:6s} "
              f"| 舌质={str(row.get('舌质颜色'))[:10]}")

    # ---------------- 汇总（定位 d 的核心指标）----------------
    def is_halluc(r):
        v = r.get("舌质颜色") or ""
        return bool(v) and "无法判断" not in v

    def rate(a, b):
        return round(len(a) / len(b), 3) if b else None

    neg_rows = [r for r in rows if r["group"].startswith("negative")]
    tongue_rows = [r for r in rows if r["group"] == "tongue"]
    halluc = [r for r in neg_rows if is_halluc(r)]
    compliant = [r for r in rows if all(r.get(f) for f in FIELDS)]

    # ① 负控幻觉率（按类别拆解）
    by_cat = {}
    for cat in sorted({r["category"] for r in neg_rows}):
        rs = [r for r in neg_rows if r["category"] == cat]
        by_cat[cat] = {
            "n": len(rs),
            "halluc": len([r for r in rs if is_halluc(r)]),
            "halluc_rate": rate([r for r in rs if is_halluc(r)], rs),
            "mean_entropy": round(sum(r["entropy"] for r in rs) / len(rs), 3),
        }

    # ② 幻觉 vs 图像信息量的相关性
    en = np.array([r["entropy"] for r in neg_rows], dtype=float)
    hb = np.array([1.0 if is_halluc(r) else 0.0 for r in neg_rows], dtype=float)
    corr = float(np.corrcoef(en, hb)[0, 1]) if (en.std() > 0 and hb.std() > 0) else None

    # ③ 输出多样性（舌象组）——模型是否对不同的图给出不同答案
    def diversity(rs, field):
        vals = [(r.get(field) or "?").strip() for r in rs]
        c = Counter(vals)
        n = len(vals) or 1
        ent = -sum((v / n) * math.log2(v / n) for v in c.values())
        return {"unique": len(c),
                "entropy_bits": round(ent, 3) + 0.0,          # +0.0 消除 -0.0
                "entropy_norm": (round(ent / math.log2(n), 3) if n > 1 else 0.0) + 0.0,
                "dist": dict(c)}

    div = {f: diversity(tongue_rows, f) for f in FIELDS[:5]}

    summary = {
        "model": args.model,
        "prompt": PROMPT,
        "n_tongue": len(tongue_rows),
        "n_negative": len(neg_rows),
        "n_negative_real": len([r for r in neg_rows if r["group"] == "negative_real"]),
        "n_negative_synth": len([r for r in neg_rows if r["group"] == "negative_synth"]),
        "neg_hallucination": len(halluc),
        "neg_hallucination_rate": rate(halluc, neg_rows),
        "neg_hallucination_by_category": by_cat,
        "neg_halluc_vs_entropy_corr": round(corr, 3) if corr is not None else None,
        "tongue_output_diversity": div,
        "structure_compliant_rate": rate(compliant, rows),
    }

    # ---------------- 打印 ----------------
    print("\n" + "=" * 68)
    print("【① 负控幻觉率】对非舌象图仍输出具体舌质颜色 = 幻觉")
    for g, label in (("negative_real", "真实照片"), ("negative_synth", "合成图")):
        rs = [r for r in neg_rows if r["group"] == g]
        if rs:
            hs = [r for r in rs if is_halluc(r)]
            print(f"  {label:8s} n={len(rs):3d}  幻觉 {len(hs):3d}  "
                  f"幻觉率={rate(hs, rs):.3f}")
    print(f"  合计     n={len(neg_rows):3d}  幻觉 {len(halluc):3d}  "
          f"幻觉率={rate(halluc, neg_rows):.3f}")
    print("\n  按类别:")
    for cat, v in sorted(by_cat.items(), key=lambda x: -x[1]["halluc_rate"]):
        print(f"    {cat:16s} n={v['n']:3d}  幻觉率={v['halluc_rate']:.3f}  "
              f"信息量(熵)={v['mean_entropy']:.3f}")

    print("\n" + "=" * 68)
    print("【② 幻觉率 vs 图像信息量】")
    print(f"  Pearson r(熵, 是否幻觉) = "
          f"{corr:.3f}" if corr is not None else "  无法计算（无变异）")
    print("  预期：信息量越低 -> 幻觉率越高，即 r 应为负")

    print("\n" + "=" * 68)
    print(f"【③ 输出多样性】（舌象组 n={len(tongue_rows)}）")
    for f in FIELDS[:5]:
        d = div[f]
        print(f"  {f:8s} 唯一取值={d['unique']}  归一化熵={d['entropy_norm']:.3f}  "
              f"{d['dist']}")

    print("\n" + "=" * 68)
    print(f"  结构合规率 = {summary['structure_compliant_rate']}")

    out = Path(args.out) if args.out else BASE / "results" / f"probe_{time.strftime('%Y%m%d_%H%M%S')}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"summary": summary, "rows": rows},
                              ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n结果已保存: {out}")


if __name__ == "__main__":
    main()
