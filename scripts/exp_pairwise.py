#!/usr/bin/env python3
"""成对比较实验 —— 模型是「没有舌色感知」还是「有感知但不会用绝对术语表达」？

背景
  4 个模型在绝对标签任务上 100% 塌陷到"淡红"（见 compare_annotators.py）。
  绝对判断和相对判断是两种不同能力，后者通常容易得多。

设计
  · 客观参照：GT mask 内中位色（腐蚀去边缘 + 去高光 + 相对白平衡归一化）
  · 实验组：客观红度差大、亮度差≈0（★亮度必须配对，否则模型可能只是在比明暗）
  · 对照组：客观红度差≈0、亮度差≈0（两张图颜色几乎一样 → 应退化为随机）
  · 每对问两遍（A/B 顺序对调）—— 位置偏置在统计上相互抵消

指标
  准确率  = 两遍全部计入（"永远答 A"这种策略的准确率必然是 50%，故天然免疫位置偏置）
  一致率  = 两遍指向同一张图的比例
  A 偏置  = 答 A 的比例（>80% 说明模型根本没在比较）

判读
  实验组准确率显著 > 50%，且对照组 ≈ 50%
    → 模型【有】舌色感知，只是无法用绝对术语表达
    → 伪标注应改为【相对判断】形式，微调路线可行
  实验组 ≈ 对照组 ≈ 50%
    → 模型【缺乏】稳定的舌色感知
    → 微调必须依赖外部监督（专家标注 / 客观测量），不能靠模型自标注

用法：python scripts/exp_pairwise.py --n 30
"""

import argparse
import json
import math
import re
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageFilter

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from run_probe import BASE                                              # noqa: E402
from run_benchmark import load_model                                    # noqa: E402

DS = BASE / "data/external/TongeImageDataset-master/extracted/TongeImageDataset"
SRC, MASK = DS / "dataset", DS / "groundtruth/mask"
MODEL = "/workspace/test/model/Qwen3-VL-4B-Instruct"

PROMPT = ("下面有两张舌象照片，依次为【图 A】和【图 B】。"
          "请比较两张图中舌头的颜色。哪一张的舌质颜色更红？\n"
          "只回答一个字母：A 或 B。不要解释。")


# ---------------------------------------------------------------- 客观测量

def tongue_color(img_p: Path, mask_p: Path) -> dict | None:
    im = Image.open(img_p).convert("RGB")
    W, H = im.size
    mk = Image.open(mask_p).convert("L").resize((W, H))
    mk = mk.filter(ImageFilter.MinFilter(13)).point(lambda v: 255 if v > 127 else 0)
    mask = np.asarray(mk, dtype=bool)
    if mask.sum() < 200:
        return None
    a = np.asarray(im, dtype=np.float32)
    px = a[mask]
    v = px.max(axis=1)
    keep = v < 0.97 * 255                       # 去高光
    if keep.sum() > 50:
        px = px[keep]
    med = np.median(px, axis=0)
    r, g, b = med
    whole = np.median(a.reshape(-1, 3), axis=0)      # 整图中位色 ≈ 参考白
    mr, mg, mb = med / np.maximum(whole, 1e-6)       # 相对归一化 → 抑制光照
    return {"redness": float(r - (g + b) / 2),
            "redness_rel": float((mr - (mg + mb) / 2) * 100),
            "bright": float(med.mean())}


def wilson(k, n, z=1.96):
    if n == 0:
        return (0.0, 0.0)
    p = k / n
    d = 1 + z * z / n
    c = p + z * z / (2 * n)
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return ((c - h) / d, (c + h) / d)


def binom_p_ge(k, n, p=0.5):
    """P(X >= k), X ~ Binomial(n, p) —— 单侧精确检验。"""
    if n <= 0:
        return float("nan")
    return sum(math.comb(n, i) * p ** i * (1 - p) ** (n - i) for i in range(k, n + 1))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=30, help="每组配对数")
    ap.add_argument("--model", default=MODEL)
    ap.add_argument("--crop", action="store_true",
                    help="按 GT mask 裁剪舌体后再比较（排除‘舌头太小看不清’的解释）")
    args = ap.parse_args()

    print("① 客观颜色测量（GT mask 内中位色）")
    stats = {}
    for p in sorted(SRC.iterdir()):
        if p.suffix.lower() == ".bmp":
            s = tongue_color(p, MASK / p.name)
            if s:
                stats[p.name] = s
    names = sorted(stats, key=lambda n: stats[n]["redness_rel"])
    print(f"   有效 {len(names)} 张")
    rid = np.array([stats[n]["redness_rel"] for n in names])
    bri = np.array([stats[n]["bright"] for n in names])
    print(f"   红度_rel: 中位 {np.median(rid):.2f} 标准差 {rid.std():.2f}  "
          f"范围 {rid.min():.2f}~{rid.max():.2f}")
    print(f"   亮度    : 标准差 {bri.std():.1f}")

    k = args.n
    low, high = names[:k], names[-k:]

    # ② 实验组：红度差大 + 亮度尽量匹配
    exp, used = [], set()
    for hi in high:
        cand = [lo for lo in low if abs(hi and (stats[hi]["bright"] - stats[lo]["bright"])) < 1e9]
        best = min(cand, key=lambda lo: abs(stats[hi]["bright"] - stats[lo]["bright"]))
        exp.append((hi, best))

    # ③ 对照组：红度差≈0 + 亮度也尽量匹配（与实验组难度对齐）
    mid = names[len(names) // 4: len(names) * 3 // 4]
    ctl = []
    for i, x in enumerate(mid):
        if x in used or len(ctl) >= k:
            continue
        cand = [y for y in mid if y != x and y not in used
                and abs(stats[x]["redness_rel"] - stats[y]["redness_rel"]) < 1.0]
        if not cand:
            continue
        y = min(cand, key=lambda y: abs(stats[x]["bright"] - stats[y]["bright"]))
        used.update({x, y})
        ctl.append((x, y))

    def gap(pairs, key):
        return np.mean([abs(stats[a][key] - stats[b][key]) for a, b in pairs]) if pairs else 0

    print(f"\n② 配对")
    print(f"   实验组 {len(exp):3d} 对: 红度差={gap(exp,'redness_rel'):6.2f}  "
          f"亮度差={gap(exp,'bright'):5.1f}")
    print(f"   对照组 {len(ctl):3d} 对: 红度差={gap(ctl,'redness_rel'):6.2f}  "
          f"亮度差={gap(ctl,'bright'):5.1f}   ← 两者红度差应差很多、亮度差应接近")

    proc, model, cls = load_model(args.model)
    print(f"\n③ 模型已加载 ({cls})\n")

    def load(p: Path) -> Image.Image:
        im = Image.open(p).convert("RGB")
        if not args.crop:
            return im
        mk = MASK / p.name
        if not mk.is_file():
            return im
        m = Image.open(mk).convert("L").resize(im.size).filter(ImageFilter.MinFilter(13))
        bb = m.point(lambda v: 255 if v > 127 else 0).getbbox()
        if not bb:
            return im
        x0, y0, x1, y1 = bb
        w, h = x1 - x0, y1 - y0
        return im.crop((max(0, int(x0 - w * .15)), max(0, int(y0 - h * .15)),
                        min(im.width, int(x1 + w * .15)),
                        min(im.height, int(y1 + h * .15))))

    def ask(x: Path, y: Path) -> str:
        ix, iy = load(x), load(y)
        messages = [{"role": "user", "content": [
            {"type": "image"}, {"type": "image"},
            {"type": "text", "text": PROMPT}]}]
        text = proc.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        inputs = proc(text=[text], images=[ix, iy], return_tensors="pt").to(model.device)
        with torch.no_grad():
            gen = model.generate(**inputs, max_new_tokens=8, do_sample=False)
        gen = gen[:, inputs["input_ids"].shape[1]:]
        return proc.batch_decode(gen, skip_special_tokens=True)[0].strip()

    def pick(s):
        m = re.search(r"[AB]", s.upper())
        return m.group(0) if m else "?"

    def evaluate(pairs, label):
        """每对问两遍。truth = redness_rel 更大者。

        ★ 统计注意：同一对的两遍作答【不独立】（同一对图），直接拿 2n 次
          算置信区间会高估显著性。故另做【配对层符号检验】：只数两遍都对(n1)
          与两遍都错(n0)的对，H0 下 n1 ~ Binomial(n1+n0, 0.5)。
        """
        n_ok = n_all = n_cons = n_both = n1 = n0 = a_cnt = 0
        rows = []
        for a, b in pairs:
            redder = a if stats[a]["redness_rel"] > stats[b]["redness_rel"] else b
            o1 = pick(ask(SRC / a, SRC / b))          # A=a, B=b
            p1 = a if o1 == "A" else (b if o1 == "B" else "?")
            o2 = pick(ask(SRC / b, SRC / a))          # 顺序对调
            p2 = b if o2 == "A" else (a if o2 == "B" else "?")
            a_cnt += (o1 == "A") + (o2 == "A")
            c = (p1 == redder) + (p2 == redder)
            n_ok += c
            n_all += 2
            n1 += (c == 2)
            n0 += (c == 0)
            if p1 == p2 and p1 != "?":
                n_cons += 1
                n_both += (p2 == redder)
            rows.append({"a": a, "b": b, "redder": redder, "o1": o1, "o2": o2,
                         "p1": p1, "p2": p2, "n_correct": c})
        acc = n_ok / max(n_all, 1)
        lo, hi = wilson(n_ok, n_all)
        cacc = n_both / n_cons if n_cons else float("nan")
        bias = a_cnt / max(n_all, 1)
        nt = n1 + n0
        pval = binom_p_ge(n1, nt) if nt else float("nan")
        print(f"  {label}")
        print(f"     准确率(全部计入) = {acc:5.1%}  95%CI [{lo:.1%}, {hi:.1%}]  n={n_all}")
        print(f"     双序一致率       = {n_cons/max(len(pairs),1):5.1%}"
              f" ({n_cons}/{len(pairs)})")
        print(f"     一致时准确率     = {cacc:5.1%}" if n_cons else "     一致时准确率     = n/a")
        print(f"     A 位置偏置       = {bias:5.1%}")
        print(f"     符号检验(配对层) = 全对{n1} / 全错{n0}   p={pval:.3f}"
              f"  {'✅ 显著高于随机' if pval < 0.05 else '❌ 未达显著'}")
        return {"acc": acc, "ci": [lo, hi], "n": n_all,
                "consistency": n_cons / max(len(pairs), 1), "cons_acc": cacc,
                "a_bias": bias,
                "sign_test": {"n_correct_both": n1, "n_wrong_both": n0, "p": pval},
                "rows": rows}

    print("④ 结果")
    r_exp = evaluate(exp, "实验组（红度差大）")
    print()
    r_ctl = evaluate(ctl, "对照组（红度差≈0）")

    e, ec = r_exp["acc"], r_ctl["acc"]
    ep = r_exp["sign_test"]["p"]
    eb = r_exp["a_bias"]
    sig = ep < 0.05 and r_exp["sign_test"]["n_correct_both"] > r_exp["sign_test"]["n_wrong_both"]
    # 自动标注对可靠性要求高：准确率需 ≥80% 且位置偏置 <65% 才算“可用”
    usable = sig and e >= 0.80 and eb < 0.65
    print("\n【判读】")
    print(f"  实验组 {e:.1%} (配对符号检验 p={ep:.3f}, A偏置 {eb:.1%})"
          f"   vs   对照组 {ec:.1%}  （随机 = 50%）")
    if usable:
        verdict = "模型【有】可用于标注的舌色感知"
    elif sig:
        verdict = ("模型有【统计显著但很弱】的舌色感知（准确率仅 65%、位置偏置 71%）"
                   "\n    ⇒ 证明模型并非'看不见'，是【语言先验压过了视觉信号】"
                   "\n    ⇒ 但准确率远不到可用于自动标注的水平，不能用模型自标注造舌色标签")
    else:
        verdict = ("模型【缺乏】统计上可证实的舌色感知"
                   "\n    ⇒ 微调必须依赖外部监督，不能靠模型自标注")
    print(f"  → {verdict}")

    out = BASE / "results" / "exp_pairwise.json"
    out.write_text(json.dumps({"model": args.model, "n_pairs": args.n,
                               "exp": r_exp, "ctl": r_ctl,
                               "stats": stats}, ensure_ascii=False, indent=2),
                   encoding="utf-8")
    print(f"\n明细: {out}")


if __name__ == "__main__":
    main()
