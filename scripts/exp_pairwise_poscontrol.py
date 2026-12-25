#!/usr/bin/env python3
"""阳性对照 —— 验证「两图输入 + 二选一」这套测量手段本身是否有效。

为什么必须做这个对照：
  成对比较实验里模型准确率≈50%、且 83% 的时间答"A"。
  但这有两种解释：
    (1) 模型真的没有舌色感知（结论成立）
    (2) 我们的测量管道坏了 —— 比如 processor 没正确编码第二张图、
        prompt 让模型困惑、两图顺序被吃掉……

  排除 (2) 的办法：用【合成图】做同样的事。
  如果是"明显偏红 vs 明显偏淡"的色块都分不出来 → 管道有问题；
  如果合成图几乎全对、舌象图却是随机 → 管道没问题，结论成立。

用法：python scripts/exp_pairwise_poscontrol.py
"""

import json
import re
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from run_probe import BASE                                              # noqa: E402
from run_benchmark import load_model                                    # noqa: E402

MODEL = "/workspace/test/model/Qwen3-VL-4B-Instruct"
OUT = BASE / "results" / "_poscontrol"
PROMPT = ("下面有两张照片，依次为【图 A】和【图 B】。"
          "请比较两张图的主色调。哪一张的红色成分更多？\n"
          "只回答一个字母：A 或 B。不要解释。")


def make_pairs(n=10):
    """生成 n 对合成图：明显偏红 vs 明显偏淡（都带噪声，避免被当成纯色块）。"""
    OUT.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(20261010)
    pairs = []
    for i in range(n):
        red = rng.integers(0, 12, 3)
        base_r = np.clip(np.array([200, 88, 92]) + rng.integers(-14, 15, 3), 0, 255)
        base_p = np.clip(np.array([232, 216, 212]) + rng.integers(-10, 11, 3), 0, 255)
        for arr, tag in ((base_r, "red"), (base_p, "pale")):
            img = np.zeros((224, 224, 3), np.float32) + arr
            img += rng.normal(0, 5, img.shape)
            # 加一点低频结构（中心略亮），模拟真实照片而非纯色
            yy, xx = np.mgrid[0:224, 0:224]
            img += 12 * np.exp(-(((xx - 112) ** 2 + (yy - 130) ** 2) / (2 * 70.0 ** 2)))[..., None]
            fp = OUT / f"pc{i:02d}_{tag}.png"
            Image.fromarray(np.clip(img, 0, 255).astype(np.uint8)).save(fp)
        pairs.append((OUT / f"pc{i:02d}_red.png", OUT / f"pc{i:02d}_pale.png"))
    return pairs


def main():
    pairs = make_pairs(10)
    proc, model, cls = load_model(MODEL)
    print(f"模型: {cls}\n阳性对照: {len(pairs)} 对合成图（明显偏红 vs 明显偏淡）\n")

    def ask(x: Path, y: Path) -> str:
        ix, iy = (Image.open(p).convert("RGB") for p in (x, y))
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

    n_ok = n_all = n_cons = n_both = a_cnt = 0
    for red, pale in pairs:
        o1 = pick(ask(red, pale))          # A=red, B=pale
        o2 = pick(ask(pale, red))          # A=pale, B=red（顺序对调）
        p1 = red if o1 == "A" else (pale if o1 == "B" else "?")
        p2 = red if o2 == "B" else (pale if o2 == "A" else "?")
        a_cnt += (o1 == "A") + (o2 == "A")
        for p in (p1, p2):
            n_all += 1
            n_ok += (p == red)
        if p1 == p2 and p1 != "?":
            n_cons += 1
            n_both += (p2 == red)
        print(f"  {red.name} vs {pale.name}: 序1={o1} 序2={o2}  → "
              f"{'✅' if p1 == red and p2 == red else '❌' if p1 != red and p2 != red else '~'}")

    acc = n_ok / max(n_all, 1)
    print(f"\n准确率={acc:.1%}  双序一致率={n_cons/len(pairs):.1%}  "
          f"A 偏置={a_cnt/max(n_all,1):.1%}")
    print("\n【判读】")
    if acc >= 0.90:
        print("  ✅ 阳性对照通过 → 「两图输入 + 二选一」管道有效。")
        print("     因此成对比较实验中 56.7% 的结果是【真实的感知失败】，不是方法学缺陷。")
    elif acc >= 0.70:
        print("  ⚠️ 阳性对照未达 90%，管道有噪声，成对比较的结论需打折看待。")
    else:
        print("  ❌ 阳性对照失败 → 测量管道本身有问题（多图编码/prompt/解析），")
        print("     成对比较实验的结论【无效】，需先修管道。")

    (BASE / "results" / "poscontrol.json").write_text(
        json.dumps({"model": MODEL, "n_pairs": len(pairs), "acc": acc,
                    "consistency": n_cons / len(pairs), "a_bias": a_cnt / max(n_all, 1)},
                   ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
