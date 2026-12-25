#!/usr/bin/env python3
"""舌象客观特征提取 —— "望"这一环的特征管线（第 3 章）。

设计原则
    · 全部确定性算法：同样输入必得同样输出，可复现、可审计
    · 特征全部"可解释"：每一项都能说出它对应舌象的哪个方面
    · ★ 分两档报告：
        A 档（可信）  形态 / 颜色 / 纹理 —— 数值稳定，能直接当特征用
        B 档（代理）  舌苔厚薄、齿痕 —— 没有标准测量方法，只作弱指标，
                      论文里必须显式声明"代理指标"

★ 关键实验：GT mask vs 预测 mask 各提一遍特征
    回答一个真问题：**分割误差（IoU 0.9775）会不会污染下游特征？**
    若两者特征差异很小 → 说明分割精度足以支撑下游，整条管线可用；
    若差异大 → 说明必须先把分割做准，这条结论本身就是第 3 章的一节。

特征清单
    形态（从掩码本身，与颜色无关）
        area_ratio        舌体面积占全图比例
        bbox_aspect       外接框宽高比
        solidity          面积 / 凸包面积（凹陷程度 → 齿痕代理）
        compactness       4πA/P²（圆度）
        perim_sq_area     周长²/面积（轮廓粗糙度 → 齿痕/裂纹代理）
        width_cv          逐行宽度的变异系数（形状不规则度）
        top_bottom_ratio  上半宽/下半宽（舌体上下形态）
        cx_rel, cy_rel    质心归一化位置
    颜色（掩码内，腐蚀去边缘 + 去高光）
        R/G/B_med, H/S/V_med, L/a/b_med     各空间中位色
        redness           R-(G+B)/2
        redness_rel       相对整图归一化（抑制光照，与亮度相关 r 更低）
        lab_a_rel         相对归一化 L*a*b* 的 a*
        V_std, S_std      亮度/饱和度离散度（舌苔不均的线索）
    纹理（掩码内灰度）
        gray_entropy      灰度熵
        lap_var           拉普拉斯方差（清晰度/纹理丰富度）
        local_std         局部标准差均值
        glcm_*            灰度共生矩阵 4 属性（对比度/同质性/能量/相关性）
        lbp_*             局部二值模式直方图（10 维均匀模式）
    舌苔代理（B 档）
        V_skew            亮度分布偏度（苔不均 → 偏态）
        bright_frac_hi    亮度超过「均值+1×标准差」的像素占比（白苔线索）
        red_frac_lo       红度 a* 低于「均值-1×标准差」的占比（苔遮盖舌质的线索）
        a_std             a* 离散度（舌质与舌苔的对比强度）

    ⚠️ 舌苔代理指标【刻意做成尺度无关】的：
       最初用绝对阈值（如 V>0.85），结果全为 0 —— 因为 BioHit 这批图整体偏暗
       （V 中位仅 0.54）。绝对阈值会随拍摄曝光失效，故改为「与舌体自身分布比较」。

用法：
    python scripts/extract_tongue_features.py --limit 5      # 冒烟
    python scripts/extract_tongue_features.py                # 全部 300 张
"""

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from scipy import ndimage
from scipy.spatial import ConvexHull

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

BASE = HERE.parent
DS = BASE / "data/external/TongeImageDataset-master/extracted/TongeImageDataset"
SRC, MASK = DS / "dataset", DS / "groundtruth/mask"
OUT = BASE / "results"
FEAT_CSV = BASE / "data" / "tongue_features.csv"
ERODE = 6                  # 腐蚀边缘像素，避免边界混合
HILIGHT = 0.97             # 高光阈值（乘 255）

SHAPE_FEATS = ["area_ratio", "bbox_aspect", "solidity", "compactness",
               "perim_sq_area", "width_cv", "top_bottom_ratio", "cx_rel", "cy_rel"]
COLOR_FEATS = ["R_med", "G_med", "B_med", "H_med", "S_med", "V_med",
               "L_med", "a_med", "b_med", "redness", "redness_rel", "lab_a_rel",
               "V_std", "S_std"]
TEX_FEATS = ["gray_entropy", "lap_var", "local_std",
             "glcm_contrast", "glcm_homogeneity", "glcm_energy", "glcm_corr"] + \
            [f"lbp_{i}" for i in range(10)]
COAT_FEATS = ["V_skew", "bright_frac_hi", "red_frac_lo", "a_std"]


# ---------------------------------------------------------------- 形态

def _num(x) -> bool:
    """是否是可用数值。

    ⚠️ 坑：np.float32 不是 Python float 的子类（只有 np.float64 是），
       所以 isinstance(x, float) 会把 float32 的值全部误判为“非数值”。
       本项目里 rgb 数组是 float32 → 颜色特征全部是 np.float32，
       曾经因此把 R/G/B/redness/H/S/V 这 8 项从鲁棒性分析中静默丢弃。
    """
    return (isinstance(x, (int, float, np.floating))
            and x is not None and x == x)      # x == x 用于排除 nan


def shape_feats(mask: np.ndarray) -> dict:
    H, W = mask.shape
    area = int(mask.sum())
    if area < 100:
        return {k: np.nan for k in SHAPE_FEATS}
    ys, xs = np.where(mask)
    x0, x1, y0, y1 = xs.min(), xs.max(), ys.min(), ys.max()
    bw, bh = x1 - x0 + 1, y1 - y0 + 1

    bnd = mask & ~ndimage.binary_erosion(mask)      # 边界像素
    perim = float(bnd.sum())

    # 凸包（点太多时抽稀，加速）
    pts = np.stack([xs, ys], 1)
    if len(pts) > 4000:
        pts = pts[:: len(pts) // 4000]
    try:
        hull_area = float(ConvexHull(pts).volume)   # 2D 下 volume 即面积
    except Exception:
        hull_area = np.nan

    widths = mask.sum(1)
    w_nz = widths[widths > 0]
    half = len(widths) // 2
    top_w = widths[:half].mean()
    bot_w = widths[half:].mean()
    # ⚠️ 有的掩码下半部分几乎为空 → 除零会造出 2e8 这种垃圾值，直接给 nan
    tbr = (top_w / bot_w) if (top_w > 0.5 and bot_w > 0.5) else np.nan

    return {
        "area_ratio": area / (H * W),
        "bbox_aspect": bw / bh,
        "solidity": area / hull_area if hull_area and hull_area > 0 else np.nan,
        "compactness": 4 * np.pi * area / (perim ** 2) if perim > 0 else np.nan,
        "perim_sq_area": perim ** 2 / area,
        "width_cv": w_nz.std() / (w_nz.mean() + 1e-6) if len(w_nz) else np.nan,
        "top_bottom_ratio": tbr,
        "cx_rel": xs.mean() / W,
        "cy_rel": ys.mean() / H,
    }


# ---------------------------------------------------------------- 颜色

def _rgb_to_hsv(a: np.ndarray) -> np.ndarray:
    """a: (N,3) float 0~255 → (N,3) H(0~1) S(0~1) V(0~1)"""
    r, g, b = a[:, 0] / 255, a[:, 1] / 255, a[:, 2] / 255
    mx = a.max(1) / 255
    mn = a.min(1) / 255
    d = mx - mn
    h = np.zeros_like(mx)
    nz = d > 1e-6
    idx = nz & (mx == r)
    h[idx] = ((g[idx] - b[idx]) / d[idx]) % 6
    idx = nz & (mx == g)
    h[idx] = (b[idx] - r[idx]) / d[idx] + 2
    idx = nz & (mx == b)
    h[idx] = (r[idx] - g[idx]) / d[idx] + 4
    h = h / 6
    s = np.where(mx > 1e-6, d / np.maximum(mx, 1e-6), 0)
    return np.stack([h, s, mx], 1)


def _rgb_to_lab(a: np.ndarray) -> np.ndarray:
    """sRGB(0~255) → CIELAB"""
    c = a / 255.0
    c = np.where(c > 0.04045, ((c + 0.055) / 1.055) ** 2.4, c / 12.92)
    M = np.array([[0.4124, 0.3576, 0.1805],
                  [0.2126, 0.7152, 0.0722],
                  [0.0193, 0.1192, 0.9505]])
    xyz = c @ M.T
    xyz = xyz / np.array([0.95047, 1.0, 1.08883])
    f = np.where(xyz > 0.008856, np.cbrt(xyz), 7.787 * xyz + 16 / 116)
    L = 116 * f[:, 1] - 16
    aa = 500 * (f[:, 0] - f[:, 1])
    bb = 200 * (f[:, 1] - f[:, 2])
    return np.stack([L, aa, bb], 1)


def color_feats(rgb: np.ndarray, region: np.ndarray) -> dict:
    px = rgb[region]
    if len(px) < 100:
        return {k: np.nan for k in COLOR_FEATS}
    v = px.max(1)
    keep = v < HILIGHT * 255                       # 去高光
    if keep.sum() > 50:
        px = px[keep]
    med = np.median(px, 0)
    hs = _rgb_to_hsv(px)[:, 0]
    # ⚠️ 色相是环形量：红色区在 0/1 两侧，直接取中位会出现 0.978 这种跳变。
    #    舌色都落在红色区，故把 >0.5 的解缠成负值，得到连续的 H。
    hs = np.where(hs > 0.5, hs - 1.0, hs)
    hsv = np.array([np.median(hs), np.median(_rgb_to_hsv(px)[:, 1]),
                    np.median(_rgb_to_hsv(px)[:, 2])])
    lab = np.median(_rgb_to_lab(px), 0)

    whole = np.median(rgb.reshape(-1, 3), 0)       # 整图中位色 ≈ 参考白
    med_rel = med / np.maximum(whole, 1e-6)
    lab_whole = np.median(_rgb_to_lab(rgb.reshape(-1, 3)), 0)

    out = {
        "R_med": med[0], "G_med": med[1], "B_med": med[2],
        "H_med": hsv[0], "S_med": hsv[1], "V_med": hsv[2],
        "L_med": lab[0], "a_med": lab[1], "b_med": lab[2],
        "redness": med[0] - (med[1] + med[2]) / 2,
        "redness_rel": (med_rel[0] - (med_rel[1] + med_rel[2]) / 2) * 100,
        "lab_a_rel": lab[1] - lab_whole[1],
        "V_std": float(px.max(1).std()),
        "S_std": float(_rgb_to_hsv(px)[:, 1].std()),
    }
    return out


# ---------------------------------------------------------------- 纹理

def _glcm(g: np.ndarray, levels=32, d=1):
    """简化灰度共生矩阵：1 个距离、4 个方向，返回 4 个属性的均值。"""
    q = np.clip((g / 256 * levels).astype(np.int16), 0, levels - 1)
    props = {"contrast": [], "homogeneity": [], "energy": [], "corr": []}
    for dy, dx in ((0, d), (d, 0), (d, d), (d, -d)):
        a = q[max(0, dy):q.shape[0] + min(0, dy), max(0, dx):q.shape[1] + min(0, dx)]
        b = q[max(0, -dy):q.shape[0] + min(0, -dy), max(0, -dx):q.shape[1] + min(0, -dx)]
        m = np.zeros((levels, levels), np.float64)
        np.add.at(m, (a.ravel(), b.ravel()), 1)
        s = m.sum()
        if s <= 0:
            continue
        m /= s
        i, j = np.mgrid[0:levels, 0:levels]
        props["contrast"].append(float(((i - j) ** 2 * m).sum()))
        props["homogeneity"].append(float((m / (1 + np.abs(i - j))).sum()))
        props["energy"].append(float((m ** 2).sum()))
        mi, mj = (m * i).sum(), (m * j).sum()
        si, sj = np.sqrt((m * (i - mi) ** 2).sum()), np.sqrt((m * (j - mj) ** 2).sum())
        props["corr"].append(float(((m * (i - mi) * (j - mj)).sum()) / (si * sj + 1e-9)))
    return {k: (np.mean(v) if v else np.nan) for k, v in props.items()}


def _lbp_hist(g: np.ndarray, p=8) -> np.ndarray:
    """基础 LBP + 均匀模式直方图（10 维）。"""
    g = g.astype(np.int16)
    h, w = g.shape
    c = g[1:h - 1, 1:w - 1]
    codes = np.zeros_like(c, dtype=np.uint16)
    offs = [(-1, -1), (-1, 0), (-1, 1), (0, 1), (1, 1), (1, 0), (1, -1), (0, -1)]
    for k, (dy, dx) in enumerate(offs):
        neigh = g[1 + dy:h - 1 + dy, 1 + dx:w - 1 + dx]
        codes |= ((neigh >= c).astype(np.uint16) << k)
    # 均匀模式：01 跳变 ≤2 的映射到 0~7，其余归 8；再加一维均值
    trans = np.zeros(256, np.int32)
    for code in range(256):
        b = [(code >> i) & 1 for i in range(p)]
        t = sum(b[i] != b[(i + 1) % p] for i in range(p))
        trans[code] = int(np.sum(b)) if t <= 2 else 8
    idx = trans[codes]
    hist = np.bincount(idx.ravel(), minlength=9).astype(np.float64)
    hist /= hist.sum() + 1e-9
    out = np.concatenate([hist[:8], [hist[8], codes.mean() / 255.0]])
    return out[:10]


def texture_feats(gray: np.ndarray, region: np.ndarray) -> dict:
    g = gray[region]
    if len(g) < 200:
        return {k: np.nan for k in TEX_FEATS}
    hist = np.bincount(g, minlength=256).astype(np.float64)
    pr = hist / hist.sum()
    pr = pr[pr > 0]
    ent = float(-(pr * np.log2(pr)).sum())

    # 拉普拉斯方差 / 局部标准差（只算一次，避免重复开销）
    g2 = gray.copy()
    g2[~region] = 0
    lap = ndimage.laplace(g2)
    lap_var = float(lap[region].var())
    mn = ndimage.uniform_filter(g2.astype(np.float32), 3)
    sq = ndimage.uniform_filter((g2.astype(np.float32)) ** 2, 3)
    local_std = float(np.sqrt(np.maximum(sq - mn ** 2, 0))[region].mean())

    out = {"gray_entropy": ent, "lap_var": lap_var, "local_std": local_std}
    # GLCM / LBP 在裁剪出的最小外接框上算（区域内空白不影响，因为区域是连通的）
    ys, xs = np.where(region)
    y0, y1, x0, x1 = ys.min(), ys.max() + 1, xs.min(), xs.max() + 1
    sub = gray[y0:y1, x0:x1]
    subm = region[y0:y1, x0:x1]
    sub = np.where(subm, sub, int(np.median(g))).astype(np.uint8)
    gcm = _glcm(sub)
    out.update({f"glcm_{k}": v for k, v in gcm.items()})
    lbp = _lbp_hist(sub)
    out.update({f"lbp_{i}": float(lbp[i]) for i in range(10)})
    return out


# ---------------------------------------------------------------- 舌苔代理

def coat_feats(rgb: np.ndarray, region: np.ndarray) -> dict:
    """舌苔代理指标 —— 全部尺度无关（相对舌体自身分布），不依赖绝对曝光。"""
    px = rgb[region]
    if len(px) < 100:
        return {k: np.nan for k in COAT_FEATS}
    v = px.max(1).astype(np.float64)
    a = _rgb_to_lab(px)[:, 1]
    return {
        "V_skew": float(((v - v.mean()) ** 3).mean() / (v.std() ** 3 + 1e-9)),
        "bright_frac_hi": float((v > v.mean() + v.std()).mean()),
        "red_frac_lo": float((a < a.mean() - a.std()).mean()),
        "a_std": float(a.std()),
    }


# ---------------------------------------------------------------- 单图

def extract(img_path: Path, mask_path: Path) -> tuple[dict, dict]:
    rgb = np.asarray(Image.open(img_path).convert("RGB"), dtype=np.float32)
    m = np.asarray(Image.open(mask_path).convert("L")) > 127
    if m.shape != rgb.shape[:2]:
        m = np.asarray(Image.open(mask_path).convert("L").resize(
            (rgb.shape[1], rgb.shape[0]))) > 127
    region = ndimage.binary_erosion(m, iterations=ERODE)   # 腐蚀去边缘
    if region.sum() < 200:
        region = m
    gray = (0.299 * rgb[..., 0] + 0.587 * rgb[..., 1] + 0.114 * rgb[..., 2])
    gray = np.clip(gray, 0, 255).astype(np.uint8)
    f = {}
    f.update(shape_feats(m))          # 形态用未腐蚀的掩码
    f.update(color_feats(rgb, region))
    f.update(texture_feats(gray, region))
    f.update(coat_feats(rgb, region))
    return f, {"rgb": rgb, "mask": m, "region": region}


# ---------------------------------------------------------------- 主流程

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--no-pred", action="store_true", help="跳过预测掩码对比")
    args = ap.parse_args()

    names = sorted(p.name for p in SRC.glob("*.bmp"))
    if args.limit:
        names = names[:args.limit]
    print(f"图片: {len(names)} 张 ｜ 腐蚀 {ERODE}px ｜ 去高光 >{HILIGHT}\n")

    rows, t0 = [], time.time()
    for i, n in enumerate(names, 1):
        f, _ = extract(SRC / n, MASK / n)
        f["file"] = n
        rows.append(f)
        if i % 50 == 0 or i == len(names):
            print(f"  [{i:3d}/{len(names)}]  {time.time()-t0:.0f}s")

    # ---------- 写出 CSV ----------
    cols = ["file"] + SHAPE_FEATS + COLOR_FEATS + TEX_FEATS + COAT_FEATS
    FEAT_CSV.parent.mkdir(parents=True, exist_ok=True)
    with FEAT_CSV.open("w", encoding="utf-8-sig") as fo:
        fo.write(",".join(cols) + "\n")
        for r in rows:
            fo.write(",".join(
                (r["file"] if c == "file" else
                 (f"{float(r[c]):.6g}" if _num(r.get(c)) else ""))
                for c in cols) + "\n")
    print(f"\n✅ 特征表: {FEAT_CSV}  ({len(rows)} 行 × {len(cols)-1} 特征)")

    # ---------- 统计 ----------
    rep = {"n": len(rows), "n_features": len(cols) - 1, "erode": ERODE, "features": {}}
    for c in cols[1:]:
        # ⚠️ 用 _num 而非 isinstance(..., float)：否则 float32 的特征会被全部丢弃
        v = np.array([float(r[c]) for r in rows if _num(r.get(c))], dtype=np.float64)
        if len(v) == 0:
            continue
        rep["features"][c] = {"n": len(v), "min": round(float(v.min()), 4),
                              "median": round(float(np.median(v)), 4),
                              "max": round(float(v.max()), 4),
                              "std": round(float(v.std()), 4),
                              "cv": round(float(v.std() / (abs(v.mean()) + 1e-9)), 4)}

    # ---------- GT mask vs 预测 mask ----------
    if not args.no_pred:
        try:
            from train_tongue_seg import SIZE as SSIZE, UNet
            import torchvision.transforms.functional as TF
            dev = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
            model = UNet(32).to(dev)
            model.load_state_dict(torch.load(OUT / "_seg_best.pt", map_location=dev))
            model.eval()
            diffs = []
            print("\n预测掩码 vs GT 掩码 的特征差异 ...")
            with torch.no_grad():
                for n in names:
                    img = Image.open(SRC / n).convert("RGB")
                    x = TF.normalize(TF.to_tensor(TF.resize(img, (SSIZE[1], SSIZE[0]))),
                                     [0.5] * 3, [0.5] * 3)[None].to(dev)
                    pr = (torch.sigmoid(model(x))[0, 0] > 0.5).cpu().numpy().astype(np.uint8)
                    pm = Image.fromarray(pr * 255).resize(img.size, Image.NEAREST)
                    tmp = OUT / "_tmp_mask.bmp"
                    pm.save(tmp)
                    f2, _ = extract(SRC / n, tmp)
                    diffs.append({c: abs(float(f2[c]) - float(rows[names.index(n)][c]))
                                  for c in cols[1:]
                                  if _num(f2.get(c)) and _num(rows[names.index(n)].get(c))})
            tmp.unlink(missing_ok=True)
            # 相对误差（用特征自身的跨图标准差归一化，绝对值才有可比性）
            rel = {}
            for c in cols[1:]:
                d = [x[c] for x in diffs if c in x]
                sd = rep["features"].get(c, {}).get("std") or 1e-9
                rel[c] = round(float(np.mean(d) / sd), 4)
            rep["mask_source_diff"] = {
                "说明": "GT mask 与预测 mask 的特征平均绝对差 / 该特征跨图标准差。"
                        "< 0.2 说明分割误差对下游特征影响可忽略",
                "per_feature": rel,
                "max_feature": max(rel, key=lambda k: rel[k]),
                "max_ratio": rel[max(rel, key=lambda k: rel[k])],
            }
            # ★ 特征分级：直接决定了哪些特征可以放心用预测掩码
            tiers = {"A_鲁棒(<=0.2)": [], "B_中等(0.2~0.5)": [], "C_敏感(>0.5)": [],
                     "D_无数据": []}
            for k, v in rel.items():
                if not _num(v):
                    tiers["D_无数据"].append(k)
                    continue
                tiers["A_鲁棒(<=0.2)" if v <= 0.2 else
                      ("B_中等(0.2~0.5)" if v <= 0.5 else "C_敏感(>0.5)")].append(k)
            rep["feature_tiers"] = tiers
            rep["结论"] = (
                "靠「掩码内部像素统计」的特征（颜色/纹理/面积/位置）对分割边界不敏感；"
                "靠「边界周长」的特征（compactness / perim_sq_area / solidity / width_cv）"
                "会被边界像素的平方放大。⇒ 用预测掩码提特征时，应优先选 A 档。")
            print(f"  最大相对差异: {rep['mask_source_diff']['max_feature']} "
                  f"= {rep['mask_source_diff']['max_ratio']}")
            print(f"  特征分级: A档鲁棒 {len(tiers['A_鲁棒(<=0.2)'])} 项 / "
                  f"B档中等 {len(tiers['B_中等(0.2~0.5)'])} 项 / "
                  f"C档敏感 {len(tiers['C_敏感(>0.5)'])} 项")
        except Exception as e:
            print(f"⚠️ 预测掩码对比跳过: {e}")

    (OUT / "feature_report.json").write_text(
        json.dumps(rep, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"✅ 统计报告: {OUT/'feature_report.json'}")

    # ---------- 打印摘要 ----------
    print("\n" + "=" * 78)
    print("【特征分布摘要】")
    for group, feats in (("形态", SHAPE_FEATS), ("颜色", COLOR_FEATS),
                         ("纹理", TEX_FEATS[:3]), ("舌苔代理", COAT_FEATS)):
        print(f"\n  {group}")
        for c in feats:
            s = rep["features"].get(c)
            if s:
                print(f"    {c:20s} 中位 {s['median']:>10.4f}  "
                      f"范围 [{s['min']:.4f}, {s['max']:.4f}]  CV {s['cv']:.3f}")


if __name__ == "__main__":
    main()
