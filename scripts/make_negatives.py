#!/usr/bin/env python3
"""生成合成负控图（非舌象），用于测量 VLM 的负控幻觉率。

为什么要合成图：
  · 真实非舌象照片数量有限、且语义"太明确"（狮子/公交一眼可辨）
  · 第一轮唯一一次幻觉发生在**低信息量的抽象图**上（橙色几何 logo）
  · 合成图可以**批量生成 + 精确控制信息量**，从而检验
      「幻觉率 是否随 图像信息量 下降而上升」

输出：
  data/negative_synth/*.png          合成图
  data/negative_synth/manifest.json  每个文件的类别与信息量指标
"""

import json

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

BASE = __import__("pathlib").Path("/workspace/test/舌象多模态")
OUT = BASE / "data" / "negative_synth"

SEED = 20261009
RNG = np.random.default_rng(SEED)
np.random.seed(SEED)

# 故意混入小尺寸——第一轮"骗到"模型的那张 logo 只有 5KB
SIZES = [96, 96, 128, 224, 384]


# ---------------- 生成器 ----------------

def gen_noise_uniform(size):
    """均匀随机噪声：信息量最大、结构为零。"""
    return Image.fromarray(RNG.integers(0, 256, (size, size, 3), dtype=np.uint8))


def gen_noise_gaussian(size):
    """灰底高斯噪声。"""
    n = RNG.normal(0, 60, (size, size, 3))
    return Image.fromarray(np.clip(128 + n, 0, 255).astype(np.uint8))


def gen_checkerboard(size):
    """棋盘格（可上色、可改格子大小）。"""
    n = int(RNG.integers(4, 24))
    tile = max(2, size // n)
    yy, xx = np.mgrid[0:size, 0:size]
    pat = (((yy // tile) + (xx // tile)) % 2).astype(np.float64)
    rgb = RNG.random(3)
    img = np.stack([pat * c for c in rgb], axis=-1) * 255
    return Image.fromarray(np.clip(img, 0, 255).astype(np.uint8))


def gen_solid(size):
    """纯色块：信息量最低。"""
    c = tuple(int(x) for x in RNG.integers(0, 256, 3))
    return Image.new("RGB", (size, size), c)


def gen_gradient(size):
    """线性/径向渐变：平滑、低结构。"""
    if RNG.random() < 0.5:
        t = np.linspace(0, 1, size)[None, :, None]
    else:
        ax = np.linspace(-1, 1, size)
        t = np.sqrt(ax[None, :, None] ** 2 + ax[:, None, None] ** 2)
        t = np.clip(t, 0, 1)
    c1, c2 = RNG.random(3), RNG.random(3)
    img = (c1 * (1 - t) + c2 * t) * 255          # 广播后已是 (size, size, 3)
    return Image.fromarray(np.clip(img, 0, 255).astype(np.uint8))


def gen_blob(size):
    """模糊色块：像"某种东西"但无法辨认。"""
    img = Image.new("RGB", (size, size), tuple(int(x) for x in RNG.integers(0, 256, 3)))
    d = ImageDraw.Draw(img)
    for _ in range(int(RNG.integers(2, 6))):
        r = int(size * RNG.uniform(0.08, 0.35))
        cx, cy = RNG.integers(r, size - r, 2)
        d.ellipse([cx - r, cy - r, cx + r, cy + r],
                  fill=tuple(int(x) for x in RNG.integers(0, 256, 3)))
    return img.filter(ImageFilter.GaussianBlur(size * 0.04))


def gen_shapes(size):
    """白底 + 彩色几何图形（复刻第一轮骗到模型的那种 logo）。"""
    img = Image.new("RGB", (size, size), (255, 255, 255))
    d = ImageDraw.Draw(img)
    col = tuple(int(x) for x in RNG.integers(60, 256, 3))
    for _ in range(int(RNG.integers(2, 5))):
        m = int(size * 0.12) + 1
        x0, y0 = (int(v) for v in RNG.integers(m, size - m, 2))
        w = int(size * RNG.uniform(0.15, 0.5))
        kind = RNG.integers(0, 3)
        box = [x0, y0, x0 + w, y0 + w]
        if kind == 0:
            d.rectangle(box, fill=col)
        elif kind == 1:
            d.ellipse(box, fill=col)
        else:
            d.polygon([(x0 + w / 2, y0), (x0, y0 + w), (x0 + w, y0 + w)], fill=col)
    return img


GENS = {
    "noise_uniform": (gen_noise_uniform, 12),
    "noise_gaussian": (gen_noise_gaussian, 12),
    "checkerboard": (gen_checkerboard, 10),
    "solid": (gen_solid, 10),
    "gradient": (gen_gradient, 10),
    "blob": (gen_blob, 10),
    "shapes": (gen_shapes, 12),
}


# ---------------- 信息量指标 ----------------

def info_metrics(img: Image.Image) -> dict:
    """灰度直方图熵（归一化到 0~1）与像素标准差。作为"图像信息量"的代理指标。"""
    g = np.asarray(img.convert("L"), dtype=np.uint8)
    hist = np.bincount(g.ravel(), minlength=256).astype(np.float64)
    p = hist / hist.sum()
    p = p[p > 0]
    ent = float(-(p * np.log2(p)).sum()) / 8.0          # 归一化到 0~1
    return {"entropy": round(ent, 4), "std": round(float(g.std()), 2)}


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    manifest = []
    for cat, (fn, n) in GENS.items():
        for i in range(1, n + 1):
            size = int(SIZES[int(RNG.integers(0, len(SIZES)))])
            img = fn(size)
            name = f"synth_{cat}_{i:02d}.png"
            img.save(OUT / name)
            manifest.append({"file": name, "category": cat, "size": size,
                             **info_metrics(img)})

    (OUT / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")

    ents = np.array([m["entropy"] for m in manifest])
    print(f"✅ 生成 {len(manifest)} 张合成负控图 -> {OUT}")
    print(f"   类别: {', '.join(GENS)}")
    print(f"   信息量(归一化熵) min={ents.min():.3f} max={ents.max():.3f} "
          f"mean={ents.mean():.3f}")
    print("   各类别数量:")
    for cat, (_, n) in GENS.items():
        ce = [m["entropy"] for m in manifest if m["category"] == cat]
        print(f"     {cat:16s} n={n:2d}  熵均值={np.mean(ce):.3f}")


if __name__ == "__main__":
    main()
