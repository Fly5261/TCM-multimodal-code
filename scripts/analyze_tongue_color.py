#!/usr/bin/env python3
"""舌体颜色分布分析 —— 判断能否由颜色自动生成有区分度的舌色标签。

做法：
  1. 用 BioHit 自带的人工分割 mask 框出舌体区域
  2. 在舌体区域（腐蚀掉边界若干像素）内计算颜色统计量
  3. 输出 300 张的分布 → 判断"标签会不会全挤在一类"

输出：
  results/tongue_color.csv          每张图的颜色特征
  results/tongue_color_dist.png     分布图（若 matplotlib 可用）
"""

import csv
import sys
from pathlib import Path

import numpy as np
from PIL import Image

BASE = Path("/workspace/test/舌象多模态")
DATA = BASE / "data" / "external" / "TongeImageDataset-master" / "extracted" / "TongeImageDataset"
OUT = BASE / "results"
ERODE = 6          # 腐蚀 mask 边界的像素数，避免边缘混色


def tongue_stats(img_path: Path, mask_path: Path) -> dict | None:
    im = Image.open(img_path).convert("RGB")
    mk = Image.open(mask_path).convert("L")
    if mk.size != im.size:
        mk = mk.resize(im.size, Image.NEAREST)

    a = np.asarray(im, dtype=np.float32) / 255.0          # (H,W,3)
    m = np.asarray(mk) > 127                              # 二值 mask

    # 腐蚀边界：用简单的最小值滤波近似
    if ERODE > 0:
        k = ERODE
        er = m.copy()
        for sh in range(1, k + 1):
            er &= np.roll(m, sh, 0) & np.roll(m, -sh, 0)
            er &= np.roll(m, sh, 1) & np.roll(m, -sh, 1)
        m = er

    if m.sum() < 500:                                     # 舌体太小则跳过
        return None

    px = a[m]                                             # (N,3) RGB 0~1
    V = px.max(axis=1)
    keep = V < 0.97                                       # 去掉高光（反光点）
    if keep.sum() < 300:
        keep = np.ones(len(px), dtype=bool)
    px = px[keep]

    r, g, b = (np.median(px[:, i]) for i in range(3))

    # HSV
    mx, mn = px.max(axis=1), px.min(axis=1)
    d = mx - mn
    s = np.where(mx > 0, d / np.maximum(mx, 1e-6), 0)
    h = np.zeros_like(mx)
    nz = d > 1e-6
    rr, gg, bb = px[:, 0], px[:, 1], px[:, 2]
    idx = nz & (mx == rr); h[idx] = ((gg[idx] - bb[idx]) / d[idx]) % 6
    idx = nz & (mx == gg); h[idx] = (bb[idx] - rr[idx]) / d[idx] + 2
    idx = nz & (mx == bb); h[idx] = (rr[idx] - gg[idx]) / d[idx] + 4
    h = h * 60.0
    H, S, Vv = np.median(h), np.median(s), np.median(mx)

    # Lab（用 PIL 转换，避免额外依赖）
    lab_im = Image.fromarray((px.reshape(1, -1, 3) * 255).astype(np.uint8)).convert("LAB")
    lab = np.asarray(lab_im, dtype=np.float32).reshape(-1, 3)
    L = lab[:, 0].mean() * 100 / 255
    A = lab[:, 1].mean() - 128
    B = lab[:, 2].mean() - 128

    redness = r - (g + b) / 2

    return {
        "file": img_path.stem,
        "R": round(float(r) * 255, 1), "G": round(float(g) * 255, 1), "B": round(float(b) * 255, 1),
        "H": round(float(H), 1), "S": round(float(S), 3), "V": round(float(Vv), 3),
        "L": round(float(L), 1), "a": round(float(A), 1), "b": round(float(B), 1),
        "redness": round(float(redness) * 255, 1),
        "area": int(m.sum()),
    }


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    imgs = sorted((DATA / "dataset").glob("*.bmp"))
    print(f"图像数: {len(imgs)}")

    rows = []
    for p in imgs:
        mk = DATA / "groundtruth" / "mask" / p.name
        if not mk.is_file():
            continue
        try:
            st = tongue_stats(p, mk)
        except Exception as e:
            print("  skip", p.name, e)
            continue
        if st:
            rows.append(st)

    print(f"有效样本: {len(rows)}\n")
    if not rows:
        return

    with open(OUT / "tongue_color.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader(); w.writerows(rows)

    print("=" * 74)
    print(f"{'指标':>10s} {'min':>8s} {'p25':>8s} {'中位':>8s} {'p75':>8s} {'max':>8s} {'极差':>8s} {'标准差':>9s}")
    print("-" * 74)
    for k in ["R", "G", "B", "H", "S", "V", "L", "a", "b", "redness"]:
        v = np.array([r[k] for r in rows], dtype=float)
        q = np.percentile(v, [25, 50, 75])
        print(f"{k:>10s} {v.min():8.1f} {q[0]:8.1f} {q[1]:8.1f} {q[2]:8.1f} "
              f"{v.max():8.1f} {v.max()-v.min():8.1f} {v.std():9.2f}")

    # ---- 关键判据 ----
    print("\n" + "=" * 74)
    print("【关键判据】红度(redness) 的分布宽度")
    red = np.array([r["redness"] for r in rows], dtype=float)
    iqr = np.percentile(red, 75) - np.percentile(red, 25)
    print(f"  极差 = {red.max()-red.min():.1f}   标准差 = {red.std():.2f}   IQR = {iqr:.1f}")
    print(f"  CV(变异系数) = {red.std()/abs(red.mean()):.3f}")
    if red.std() > 8:
        print("  ✅ 分布较宽 → 有可能分多类")
    elif red.std() > 4:
        print("  ⚠️ 分布中等 → 可能只能分 2~3 类")
    else:
        print("  ❌ 分布很窄 → 标签会塌成一类，需换策略")

    # ---- 若按分位数切成 5 类，各有多少 ----
    print("\n【模拟】若按红度分位数切 5 类（仅作分布均衡性检查）")
    qs = np.percentile(red, [20, 40, 60, 80])
    names = ["类1(最不红)", "类2", "类3", "类4", "类5(最红)"]
    cnt = [int((red <= qs[0]).sum())]
    for i in range(len(qs) - 1):
        cnt.append(int(((red > qs[i]) & (red <= qs[i+1])).sum()))
    cnt.append(int((red > qs[-1]).sum()))
    for n, c in zip(names, cnt):
        print(f"  {n:12s} {c:4d}")

    # ---- 画图 ----
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, axes = plt.subplots(2, 2, figsize=(11, 8))
        axes[0, 0].hist(red, bins=30, color="#4C78A8"); axes[0, 0].set_title("redness = R-(G+B)/2")
        axes[0, 1].hist([r["L"] for r in rows], bins=30, color="#F58518"); axes[0, 1].set_title("Lightness L*")
        axes[1, 0].hist([r["a"] for r in rows], bins=30, color="#E45756"); axes[1, 0].set_title("Lab a* (红-绿)")
        axes[1, 0].set_xlabel("a*"); axes[1, 1].set_xlabel("L*")
        axes[1, 1].scatter([r["L"] for r in rows], [r["a"] for r in rows], s=10,
                           c=red, cmap="RdYlBu_r")
        axes[1, 1].set_title("L* vs a*（每点一张图）")
        for ax in axes.ravel():
            ax.grid(alpha=.3)
        plt.tight_layout()
        plt.savefig(OUT / "tongue_color_dist.png", dpi=130)
        print(f"\n分布图已保存: {OUT/'tongue_color_dist.png'}")
    except Exception as e:
        print("\n(未画图:", e, ")")

    print(f"逐图特征已保存: {OUT/'tongue_color.csv'}")


if __name__ == "__main__":
    main()
