#!/usr/bin/env python3
"""光照归一化对比实验 —— 判断舌体颜色差异有多少来自光照。

问题：直接统计舌体颜色时，redness 的差异可能主要来自拍摄光照/白平衡，
      而不是舌象本身。

做法：对同一批图施加多种光照归一化，比较
      ① 离散度（std / CV）—— 是否还保有区分度
      ② 与"整图亮度"的相关性 —— 是否还受光照驱动
      ③ 二聚类分离度 —— 是否还存在自然分组

判据：理想的归一化应让 **离散度保持** 而 **与亮度相关性下降**。
"""

import csv
from pathlib import Path

import numpy as np
from PIL import Image

BASE = Path("/workspace/test/舌象多模态")
DATA = BASE / "data" / "external" / "TongeImageDataset-master" / "extracted" / "TongeImageDataset"
OUT = BASE / "results"
ERODE = 6


def erode(m: np.ndarray, k: int) -> np.ndarray:
    er = m.copy()
    for sh in range(1, k + 1):
        er &= np.roll(m, sh, 0) & np.roll(m, -sh, 0)
        er &= np.roll(m, sh, 1) & np.roll(m, -sh, 1)
    return er


# ---------- 光照归一化方法 ----------

def n_none(a, m):
    return a


def n_grayworld(a, m):
    """Gray World：假设整图平均色为灰，逐通道缩放到同一均值。"""
    means = a.reshape(-1, 3).mean(0) + 1e-6
    return np.clip(a * (means.mean() / means), 0, 1)


def n_whitepatch(a, m):
    """White Patch：以整图 99 分位像素为白参考。"""
    ref = np.percentile(a.reshape(-1, 3), 99, axis=0) + 1e-6
    return np.clip(a / ref * ref.mean(), 0, 1)


def n_sog6(a, m):
    """Shades of Gray (p=6)。"""
    p = 6
    ref = (np.power(a.reshape(-1, 3), p).mean(0)) ** (1 / p) + 1e-6
    return np.clip(a * (ref.mean() / ref), 0, 1)


def n_relative(a, m):
    """相对量：用整图做光照参考，舌体减去整图偏移。"""
    whole = a.reshape(-1, 3).mean(0)
    return np.clip(a - whole + 0.5, 0, 1)


METHODS = {
    "原始(无归一化)": n_none,
    "Gray World": n_grayworld,
    "White Patch": n_whitepatch,
    "Shades of Gray p6": n_sog6,
    "相对整图归一化": n_relative,
}


def stat(a: np.ndarray, m: np.ndarray) -> dict:
    px = a[m]
    V = px.max(1)
    keep = V < 0.97
    px = px[keep] if keep.sum() > 300 else px
    r, g, b = (float(np.median(px[:, i])) for i in range(3))
    redness = (r - (g + b) / 2) * 255
    rg = r / max(g, 1e-6)
    return {"redness": redness, "R_G": rg,
            "S": float(np.median((px.max(1) - px.min(1)) / np.maximum(px.max(1), 1e-6)))}


def main():
    imgs = sorted((DATA / "dataset").glob("*.bmp"))
    print(f"图像数: {len(imgs)}\n")

    results = {k: [] for k in METHODS}
    bright = []                      # 整图亮度，作为"光照强度"代理

    for p in imgs:
        mk_path = DATA / "groundtruth" / "mask" / p.name
        if not mk_path.is_file():
            continue
        a = np.asarray(Image.open(p).convert("RGB"), dtype=np.float32) / 255.0
        mk = np.asarray(Image.open(mk_path).convert("L")) > 127
        if mk.shape != a.shape[:2]:
            mk = np.asarray(Image.open(mk_path).convert("L").resize((a.shape[1], a.shape[0])), np.uint8) > 127
        m = erode(mk, ERODE)
        if m.sum() < 500:
            continue
        bright.append(float(a.reshape(-1, 3).mean()))
        for name, fn in METHODS.items():
            try:
                results[name].append(stat(fn(a, m), m))
            except Exception:
                results[name].append({"redness": np.nan, "R_G": np.nan, "S": np.nan})

    bright = np.array(bright)
    print("=" * 88)
    print(f"{'归一化方法':<20s} {'redness std':>12s} {'CV':>8s} {'与亮度相关r':>12s} "
          f"{'2类分离度':>10s} {'R/G std':>9s}")
    print("-" * 88)

    rows_out = []
    for name in METHODS:
        red = np.array([d["redness"] for d in results[name]], dtype=float)
        rg = np.array([d["R_G"] for d in results[name]], dtype=float)
        ok = ~np.isnan(red)
        red_ok, b_ok = red[ok], bright[ok]
        cv = red_ok.std() / abs(red_ok.mean())
        r_corr = float(np.corrcoef(red_ok, b_ok)[0, 1])

        # 2-类分离度：把 redness 一维二聚类（用中位数初值 + 几次迭代）
        c1, c2 = np.percentile(red_ok, 25), np.percentile(red_ok, 75)
        for _ in range(30):
            lab = np.abs(red_ok - c1) < np.abs(red_ok - c2)
            if lab.sum() == 0 or (~lab).sum() == 0:
                break
            c1, c2 = red_ok[lab].mean(), red_ok[~lab].mean()
        sep = abs(c2 - c1) / (red_ok.std() + 1e-9)

        print(f"{name:<20s} {red_ok.std():>12.2f} {cv:>8.3f} {r_corr:>12.3f} "
              f"{sep:>10.2f} {rg[ok].std():>9.4f}")
        rows_out.append({"method": name, "redness_std": round(red_ok.std(), 3),
                         "cv": round(cv, 4), "corr_with_brightness": round(r_corr, 3),
                         "cluster_sep": round(float(sep), 3)})

    print("\n【读法】")
    print("  与亮度相关 r：越接近 0 越好（说明不再受光照驱动）")
    print("  2类分离度：>2 说明有较清晰的两群；≈1 说明是连续的、没有自然分组")
    print("  redness std：太小（<4）说明区分度不足")

    with open(OUT / "normalize_compare.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows_out[0].keys()))
        w.writeheader(); w.writerows(rows_out)
    print(f"\n结果已保存: {OUT/'normalize_compare.csv'}")


if __name__ == "__main__":
    main()
