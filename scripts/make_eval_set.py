#!/usr/bin/env python3
"""构建扩大的评测集（14 → 60 张）—— 按客观舌色分层抽样。

为什么要扩
    现有一致性/鲁棒性实验只用了 14 张图 → 诚实率 7.1% 其实是 3/42、
    漂移率 7.1% 其实是 1/14。分母太小，经不起追问。
    BioHit 有 300 张带 GT mask 的图，正好可以补。

为什么按"客观舌色"分层（而不是随机抽）
    评测集必须**覆盖舌色的整个范围**，否则"模型区分不了舌色"这个结论
    可能是被样本同质性造成的。按 objective redness 分位抽样，
    能保证从"最淡白"到"最红绛"都有代表。
    这与学长 v2 §8.2 的测试集设计（按舌色分类取样）目标一致，
    但样本没有人工标签，所以用客观测量代替人工分类。

分层规则
    · 按 redness_rel（GT mask 内中位色，相对白平衡归一化）排序分 4 档
    · 每档等距取样，保证覆盖每档内部的范围
    · 另外强制纳入最暗的若干张 —— 这是**真实的**"光线差"样本，
      比合成过暗更能检验诚实率

产出
    data/tongue60/                 60 张 jpg（14 原有 + 46 新增）
    data/tongue60/manifest.json    选择依据与每张的客观测量

用法：
    python scripts/make_eval_set.py                 # 默认 46 张来自 BioHit
    python scripts/make_eval_set.py --n-biohit 30
"""

import argparse
import json
import shutil
import sys
from pathlib import Path

import numpy as np
from PIL import Image

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from exp_pairwise import tongue_color                                  # noqa: E402

BASE = Path("/workspace/test/舌象多模态")
DS = BASE / "data/external/TongeImageDataset-master/extracted/TongeImageDataset"
SRC, MASK = DS / "dataset", DS / "groundtruth/mask"
TONGUE14 = BASE / "data" / "tongue"
OUT = BASE / "data" / "tongue60"
IMG_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
N_DARK = 4          # 强制纳入的最暗张数（真实"光线差"样本）


def natural(p: Path):
    import re
    m = re.search(r"\d+", p.stem)
    return int(m.group()) if m else 10 ** 9


def pick_even(items, k):
    """在列表里等距取 k 个（保证覆盖两端）。"""
    if k >= len(items):
        return list(items)
    idx = np.linspace(0, len(items) - 1, k).round().astype(int)
    return [items[i] for i in dict.fromkeys(idx)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-biohit", type=int, default=46)
    ap.add_argument("--out", default=str(OUT))
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    # ---------- ① 客观测量 BioHit 全部 300 张 ----------
    print("① 客观颜色测量（BioHit 300 张，GT mask 内中位色）...")
    stats = {}
    for p in sorted(SRC.iterdir(), key=natural):
        if p.suffix.lower() != ".bmp":
            continue
        s = tongue_color(p, MASK / p.name)
        if s:
            stats[p.name] = s
    print(f"   有效 {len(stats)} 张")
    red = {k: v["redness_rel"] for k, v in stats.items()}
    bri = {k: v["bright"] for k, v in stats.items()}
    names = sorted(stats, key=lambda n: red[n])
    vals = np.array([red[n] for n in names])
    print(f"   redness_rel: 中位 {np.median(vals):.2f}  "
          f"范围 {vals.min():.2f}~{vals.max():.2f}  标准差 {vals.std():.2f}")

    # ---------- ② 分 4 档等距取样 ----------
    q = [names[i * len(names) // 4:(i + 1) * len(names) // 4] for i in range(4)]
    n_dark = min(N_DARK, max(args.n_biohit // 10, 2))
    n_main = args.n_biohit - n_dark
    per = [n_main // 4] * 4
    for i in range(n_main - sum(per)):        # 余数补到中间两档
        per[1 + i % 2] += 1
    chosen = []
    for i, bucket in enumerate(q):
        got = pick_even(bucket, per[i])
        chosen += got
        print(f"   档{i+1} (redness {red[bucket[0]]:6.2f} ~ {red[bucket[-1]]:6.2f}) "
              f"→ 取 {len(got)} 张")

    # ---------- ③ 强制纳入最暗的若干张（真实"光线差"）----------
    darkest = sorted(stats, key=lambda n: bri[n])[:n_dark * 2]
    added = [n for n in darkest if n not in chosen][:n_dark]
    chosen += added
    print(f"   强制纳入最暗 {len(added)} 张（真实光线差样本）: "
          f"{[f'{n}(bright={bri[n]:.0f})' for n in added]}")

    # ---------- ④ 落盘 ----------
    manifest = {"criteria": {
        "source": "BioHit TongeImageDataset + 原有 data/tongue 14 张",
        "stratify": "按 redness_rel（GT mask 内中位色，相对白平衡归一化）分 4 档等距抽样",
        "extra": f"强制纳入最暗 {n_dark} 张作为真实'光线差'样本",
        "n_biohit": args.n_biohit,
    }, "images": []}

    n_old = 0
    for p in sorted(TONGUE14.iterdir()):
        if p.suffix.lower() not in IMG_EXT:
            continue
        dst = out / p.name
        if not dst.is_file():
            shutil.copy2(p, dst)
        manifest["images"].append({"file": p.name, "origin": "tongue14"})
        n_old += 1

    for name in chosen:
        dst = out / f"biohit_{Path(name).stem}.jpg"
        if not dst.is_file():
            Image.open(SRC / name).convert("RGB").save(dst, quality=92)
        manifest["images"].append({
            "file": dst.name, "origin": "biohit", "src": name,
            "redness_rel": round(red[name], 3), "bright": round(bri[name], 1)})

    manifest["n_total"] = len(manifest["images"])
    manifest["n_biohit_used"] = len(chosen)
    (out / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")

    print(f"\n✅ 评测集: {out}")
    print(f"   共 {manifest['n_total']} 张（原有 {n_old} + BioHit {len(chosen)}）")
    print(f"   清单: {out / 'manifest.json'}")
    print(f"\n下一步：\n"
          f"  python scripts/run_consistency.py --src {out}\n"
          f"  python scripts/run_robustness.py --src {out}")


if __name__ == "__main__":
    main()
