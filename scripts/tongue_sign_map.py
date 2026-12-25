#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""「望」侧第二层：国标舌象描述 ↔ 44 维客观特征 的映射与假设检验。

为什么需要它
    《中医体质分类与判定》ZYYXH/T157-2009 §3 给九种体质都写了舌象
    （如「阳虚质—舌淡胖嫩」「湿热质—舌质偏红，苔黄腻」）。
    这句话让「图像 → 体质」有了法定依据 —— 但**必须先证明图像特征
    真的测得出这些舌象**，否则整条链路是空的。

本模块做两件事
    ① 把国标舌象词汇表固化成数据（带出处）
    ② 把「舌象术语 → 特征方向」写成**可检验的先验假设**；
       给定人工标注后，用 Mann-Whitney U + Cliff's delta 检验是否成立

用法
    python scripts/tongue_sign_map.py --stats
    python scripts/tongue_sign_map.py --test data/tcm/sign_labels.csv
"""

import argparse
import csv
import os
import sys
from collections import defaultdict

import numpy as np
from scipy.stats import mannwhitneyu

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
FEAT_CSV = os.path.join(ROOT, 'data', 'tongue_features.csv')

# ---------------------------------------------------------------------------
# ① 国标舌象描述（ZYYXH/T157-2009 §3「中医体质 9 种基本类型与特征」原文摘录）
#    出处：中医体质分类与判定(ZYYXH/T157-2009)[S]. 中华中医药学会, 2009.
#          亦见 世界中西医结合杂志, 2009, 4(04): 303-304.
# ---------------------------------------------------------------------------
GUIDELINE_SIGNS = {
    "平和质": ["舌色淡红", "苔薄白"],
    "气虚质": ["舌淡红", "舌边有齿痕"],
    "阳虚质": ["舌淡胖嫩"],
    "阴虚质": ["舌红少津"],
    "痰湿质": ["苔腻"],
    "湿热质": ["舌质偏红", "苔黄腻"],
    "血瘀质": ["舌质紫黯", "舌有瘀点", "舌下络脉紫黯或增粗"],
    "气郁质": ["舌淡红", "苔薄白"],
    "特禀质": [],                      # 标准未给舌象
}

# ---------------------------------------------------------------------------
# ② 标注用舌象术语表（本模块统一用它，便于跨实验对齐）
# ---------------------------------------------------------------------------
SIGN_VOCAB = {
    "舌色": ["舌淡白", "舌淡红", "舌红", "舌绛", "舌紫黯"],
    "苔色": ["苔白", "苔黄"],
    "苔质": ["苔薄", "苔厚腻", "苔少"],
    "舌形": ["舌胖嫩", "舌瘦", "舌边有齿痕"],
}

# ---------------------------------------------------------------------------
# ③ ★ 先验假设：舌象术语 → 期望的特征方向（+1 该组偏高 / -1 该组偏低）
#    这些是**待检验的假设，不是已知事实** —— 成立与否由 --test 给出数据答案。
#    特征名与 scripts/extract_tongue_features.py 的 44 维输出一致。
# ---------------------------------------------------------------------------
PRIOR = {
    # 红色系：红度越高、明度越低
    "舌淡白": [("redness_rel", -1), ("lab_a_rel", -1), ("V_med", +1)],
    "舌淡红": [("redness_rel", 0), ("V_med", 0)],
    "舌红": [("redness_rel", +1), ("lab_a_rel", +1), ("V_med", -1)],
    "舌绛": [("redness_rel", +1), ("lab_a_rel", +1), ("V_med", -1)],
    # 紫黯 = 偏紫（a* 高）且暗（V 低）
    "舌紫黯": [("lab_a_rel", +1), ("V_med", -1), ("red_frac_lo", +1)],
    # 苔色：黄苔偏黄（b* 高、H 偏低）
    "苔白": [("b_med", -1), ("V_med", +1)],
    "苔黄": [("b_med", +1), ("H_med", -1)],
    # 苔质：厚腻 = 纹理复杂、亮度不均；薄/少 = 纹理平淡
    "苔厚腻": [("glcm_contrast", +1), ("lbp_9", +1), ("V_std", +1), ("S_std", +1)],
    "苔薄": [("glcm_contrast", -1), ("V_std", -1)],
    "苔少": [("glcm_contrast", -1), ("glcm_homogeneity", +1)],
    # 舌形
    "舌胖嫩": [("area_ratio", +1), ("compactness", +1), ("solidity", +1)],
    "舌瘦": [("area_ratio", -1), ("compactness", -1)],
    "舌边有齿痕": [("solidity", -1), ("perim_sq_area", +1), ("width_cv", +1)],
}


# ---------------------------------------------------------------------------
# 特征加载
# ---------------------------------------------------------------------------

def load_features(path=FEAT_CSV):
    """返回 (files, {特征名: np.array})。"""
    with open(path, encoding='utf-8-sig') as f:
        rows = list(csv.DictReader(f))
    if not rows:
        sys.exit(f'特征文件为空: {path}')
    files = [r['file'] for r in rows]
    names = [k for k in rows[0] if k != 'file']
    data = {}
    for k in names:
        vals = []
        for r in rows:
            try:
                vals.append(float(r[k]))
            except (TypeError, ValueError):
                vals.append(np.nan)
        data[k] = np.asarray(vals, dtype=float)
    return files, data


def pct_rank(x):
    """把特征值转成 0~100 的百分位（忽略 nan）。"""
    v = np.asarray(x, dtype=float)
    out = np.full(v.shape, np.nan)
    ok = ~np.isnan(v)
    if ok.sum() < 2:
        return out
    order = v[ok].argsort().argsort()
    out[ok] = order / (ok.sum() - 1) * 100
    return out


def show_stats(files, data):
    print(f'样本 {len(files)} 条 ｜ 特征 {len(data)} 维')
    print('\n[关键特征分布（用于给规则/阈值定基线）]')
    keys = ['redness_rel', 'lab_a_rel', 'V_med', 'S_med', 'b_med', 'H_med',
            'glcm_contrast', 'lbp_9', 'area_ratio', 'solidity', 'compactness',
            'perim_sq_area']
    print(f"{'特征':18s} {'P10':>8s} {'P25':>8s} {'P50':>8s} {'P75':>8s} {'P90':>8s}")
    for k in keys:
        if k not in data:
            continue
        v = data[k][~np.isnan(data[k])]
        q = np.percentile(v, [10, 25, 50, 75, 90])
        print(f'{k:18s} ' + ' '.join(f'{x:8.4f}' for x in q))


def cliff_delta(a, b):
    """Cliff's delta 效应量：>0 表示 a 组偏大。"""
    a, b = np.asarray(a, float), np.asarray(b, float)
    gt = sum((x > b).sum() for x in a)
    lt = sum((x < b).sum() for x in a)
    return (gt - lt) / (len(a) * len(b)) if len(a) * len(b) else float('nan')


def read_labels(path):
    """读标注文件 → {原始名: [标签, ...]}。支持两种格式：

    长格式（手写）:  file,label
    宽格式（标注工具导出）: file,src,舌色,苔色,苔质,舌形   （多选用 | 分隔）

    ★ 优先用 src 列（特征表里的原始名），因为 tongue60/ 里的图是重命名副本。
    """
    with open(path, encoding='utf-8-sig') as f:
        rows = list(csv.DictReader(f))
    if not rows:
        sys.exit(f'标注文件为空: {path}')
    out = {}
    if 'label' in rows[0]:
        for r in rows:
            out.setdefault(r['file'].strip(), []).append(r['label'].strip())
        return out
    for r in rows:
        key = (r.get('src') or '').strip() or r['file'].strip()
        labs = []
        for k, v in r.items():
            if k in ('file', 'src') or not v:
                continue
            labs += [x.strip() for x in str(v).split('|') if x.strip()]
        out[key] = labs
    return out


def rel_iqr(v):
    """相对离散度 IQR/|中位数| —— 判断该特征在本数据集上是否有区分度。

    ★ 若某特征在数据里几乎恒定，对它做组间检验只会撞噪声 ——
      这就是「lbp_9」和「solidity」会报出方向相反的原因。
    """
    v = np.asarray(v, dtype=float)
    v = v[~np.isnan(v)]
    if len(v) < 4:
        return float('nan')
    q25, q50, q75 = np.percentile(v, [25, 50, 75])
    return float((q75 - q25) / (abs(q50) + 1e-9))


def test_priors(files, data, label_csv, min_iqr=0.10):
    """按人工舌象标注，逐一检验 PRIOR 里的方向假设。"""
    labels = read_labels(label_csv)

    idx = {os.path.basename(f): i for i, f in enumerate(files)}
    groups = defaultdict(list)
    n_miss = 0
    for fn, labs in labels.items():
        key = os.path.basename(fn)
        if key not in idx:
            n_miss += 1
            continue
        for lb in labs:
            groups[lb].append(idx[key])
    if not groups:
        sys.exit('标注文件里的 file 一个都没匹配上（检查文件名）')

    print(f'标注 {len(labels)} 张图 ｜ 匹配上 {len(labels) - n_miss} 张 ｜ '
          f'术语 {len(groups)} 类')
    print('  ' + '  '.join(f'{k}({len(v)})' for k, v in
                          sorted(groups.items(), key=lambda x: -len(x[1]))))
    hit = [k for k in groups if k in PRIOR]
    if not hit:
        print('\n⚠️ 标注里的术语都不在 PRIOR 里，无法检验。PRIOR 含: '
              + '、'.join(PRIOR))
        return

    print(f"\n{'舌象术语':12s} {'特征':18s} {'预期':>5s} {'该组中位':>10s} "
          f"{'其余中位':>10s} {'delta':>8s} {'p':>9s} 判定")
    n_ok = n_tot = 0
    skipped = []
    for sign, priors in PRIOR.items():
        if sign not in groups:
            continue
        gi = groups[sign]
        if len(gi) > 0.8 * len(files):
            print(f'{sign:12s} —— 覆盖 {len(gi)}/{len(files)} 张（>80%），'
                  f'无法与「其余」区分，跳过')
            continue
        gj = [i for k, v in groups.items() if k != sign for i in v]
        for feat, direction in priors:
            if feat not in data or direction == 0:
                continue
            riq = rel_iqr(data[feat])
            if not (riq == riq) or riq < min_iqr:
                skipped.append((sign, feat, riq))
                continue
            a, b = data[feat][gi], data[feat][gj]
            a, b = a[~np.isnan(a)], b[~np.isnan(b)]
            if len(a) < 3 or len(b) < 3:
                continue
            d = cliff_delta(a, b)
            try:
                p = mannwhitneyu(a, b, alternative='two-sided').pvalue
            except ValueError:
                continue
            ok = (d > 0) == (direction > 0)
            n_tot += 1
            n_ok += ok
            sig = ' ★' if (ok and p < 0.05 and abs(d) > 0.3) else ''
            print(f'{sign:12s} {feat:18s} {direction:>5d} {np.median(a):>10.4f} '
                  f'{np.median(b):>10.4f} {d:>8.3f} {p:>9.4f} '
                  f'{"✅方向一致" if ok else "❌方向相反"}'
                  f'{sig}')
    if skipped:
        print('\n[已跳过：特征在本数据集上区分度过低，检验无意义]')
        for sign, feat, riq in skipped:
            r = '—' if not (riq == riq) else f'{riq:.4f}'
            print(f'  {sign:12s} {feat:18s} IQR/中位 = {r}')
    if n_tot:
        print(f'\n方向假设成立率 = {n_ok}/{n_tot} = {n_ok/n_tot:.1%}')
        print('★ 注意：方向一致 ≠ 有区分力；要 d 明显偏离 0 且 p<0.05 才算真信号。')
    else:
        print('\n没有可检验的组合（标注太少或标签不在 PRIOR 里）')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--feat', default=FEAT_CSV)
    ap.add_argument('--stats', action='store_true', help='打印特征分位数基线')
    ap.add_argument('--test', default=None, help='人工标注 CSV（file,label 或 file,src,...）')
    ap.add_argument('--min-iqr', type=float, default=0.10,
                    help='特征区分度下限 IQR/|中位|；低于此值的检验会被跳过（默认 0.10）')
    args = ap.parse_args()

    files, data = load_features(args.feat)
    if args.test:
        test_priors(files, data, args.test, min_iqr=args.min_iqr)
    else:
        show_stats(files, data)
        print('\n[国标舌象描述（ZYYXH/T157-2009）]')
        for t, signs in GUIDELINE_SIGNS.items():
            print(f'  {t}: {"、".join(signs) if signs else "—"}')
        print('\n下一步：对 60 张图按 SIGN_VOCAB 做人工标注 → '
              'python scripts/tongue_sign_map.py --test <标注.csv>')


if __name__ == '__main__':
    main()
