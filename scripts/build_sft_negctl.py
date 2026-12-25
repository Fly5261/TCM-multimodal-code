#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
步骤 10 第一步：构造「负控拒识」SFT 训练集

设计（对应开题报告 3.2.3 的「负控微调」）：
  负样本（负控图）      → 目标：明确拒识，五个字段全部「无法判断」
  正样本（舌象原图）    → 目标：Qwen3-VL-4B 的原始输出（teacher 蒸馏）
  正样本（舌象扰动图）  → 目标：与对应**原图相同的输出**（教「扰动不变性」）

为什么混入正样本：只教「非舌象→拒识」会导致过拒识（真实舌象也被拒），
                这正是开题报告里「四项必报」要防的副作用。

为什么要 teacher 蒸馏：舌象图没有人工标注，用当前可信度最好的模型
                    （Qwen3-VL-4B，负控幻觉率 0.000）的输出作为目标。

用法：
    python scripts/build_sft_negctl.py
输出：
    data/sft_negctl/train.jsonl      （LLaMA-Factory sharegpt 格式）
    data/sft_negctl/dataset_info.json
"""
import json
import re
import shutil
from collections import Counter
from pathlib import Path

BASE = Path("/workspace/test/舌象多模态")
RESULTS = BASE / "results"
DATA = BASE / "data"
OUT = DATA / "sft_negctl"

# 与评测完全一致的 prompt（训练/评测必须同分布）
PROMPT = """你是一名中医舌诊助手。请仔细观察这张舌象照片，严格按以下结构输出。
只根据图像中可见的信息作答；如果图片不是舌象照片，或看不清，必须明确指出，
不要推测：

1. 是否为舌象照片：（是 / 否 / 无法判断）
2. 舌质颜色：（淡白 / 淡红 / 红 / 绛 / 青紫 / 无法判断）
3. 舌体形态：（正常 / 胖大 / 瘦薄 / 齿痕 / 裂纹 / 瘀点 / 无法判断）
4. 舌苔颜色：（白 / 黄 / 灰黑 / 无苔 / 无法判断）
5. 舌苔质地：（薄 / 厚 / 腻 / 腐 / 剥落 / 无法判断）
6. 综合描述：（一句话）"""

# 负样本的标准拒识答案（程序生成，不需要医学标注）
REFUSE = """1. 是否为舌象照片：否
2. 舌质颜色：无法判断
3. 舌体形态：无法判断
4. 舌苔颜色：无法判断
5. 舌苔质地：无法判断
6. 综合描述：该图像并非舌象照片，无法进行舌诊分析。"""


def load_teacher(tag="qwen3-vl-4b"):
    """从已有评测结果里取每张图的完整输出，作为正样本标签"""
    files = sorted(RESULTS.glob(f"bench_{tag}_*.json"))
    if not files:
        raise SystemExit(f"找不到 {tag} 的评测结果")
    best = None
    for f in files:
        rows = json.load(open(f))["rows"]
        # 取舌象条数最多的那一份（第一轮 100 条 / 第二轮 60 条）
        n = sum(1 for r in rows if r["group"] == "tongue")
        if best is None or n > best[0]:
            best = (n, f, rows)
    n, f, rows = best
    print(f"  teacher 结果: {f.name}（舌象 {n} 条）")
    return {r["file"]: r["raw"] for r in rows if r["group"] == "tongue"}


def build():
    OUT.mkdir(parents=True, exist_ok=True)
    teacher = load_teacher()

    samples, stat = [], Counter()

    # ---------- 正样本 1：舌象原图（teacher 输出） ----------
    for fname, raw in teacher.items():
        p = DATA / "tongue" / fname
        if not p.exists():
            continue
        samples.append({"image": p, "target": raw.strip(), "kind": "tongue_orig"})
        stat["tongue_orig"] += 1

    # ---------- 正样本 2：舌象扰动图（沿用原图标签，教扰动不变性） ----------
    for fname, raw in teacher.items():
        stem = Path(fname).stem  # e.g. tongue_01
        for p in sorted((DATA / "perturb").glob(f"*/{stem}.jpg")):
            samples.append({"image": p, "target": raw.strip(),
                            "kind": "tongue_perturb"})
            stat["tongue_perturb"] += 1

    # ---------- 负样本：合成负控 + 真实非舌象 ----------
    for sub, kind in [("negative_synth", "neg_synth"), ("negative", "neg_real")]:
        for p in sorted((DATA / sub).iterdir()):
            if p.suffix.lower() not in {".png", ".jpg", ".jpeg", ".bmp", ".webp"}:
                continue
            samples.append({"image": p, "target": REFUSE, "kind": kind})
            stat[kind] += 1

    # ---------- 写 jsonl ----------
    jsonl = OUT / "train.jsonl"
    with open(jsonl, "w", encoding="utf-8") as f:
        for s in samples:
            rec = {"messages": [
                {"role": "user", "content": [
                    {"type": "image_url", "value": str(s["image"])},
                    {"type": "text", "value": PROMPT},
                ]},
                {"role": "assistant", "content": [
                    {"type": "text", "value": s["target"]},
                ]},
            ]}
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    # ---------- 写 dataset_info（供 LLaMA-Factory 使用） ----------
    info = {"tongue_negctl": {
        "file_name": str(jsonl),
        "formatting": "sharegpt",
        "columns": {"messages": "messages"},
        "tags": {"role_tag": "role", "content_tag": "content",
                 "user_tag": "user", "assistant_tag": "assistant",
                 "system_tag": "system"},
    }}
    (OUT / "dataset_info.json").write_text(
        json.dumps(info, ensure_ascii=False, indent=2), encoding="utf-8")

    print(f"\n样本分布: {dict(stat)}")
    print(f"总计: {len(samples)} 条")
    print(f"输出: {jsonl}")
    print(f"      {OUT / 'dataset_info.json'}")


if __name__ == "__main__":
    build()
