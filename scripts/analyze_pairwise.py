#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""分析成对比较结果：从两两比较恢复排序，并与人眼/客观特征对照。

为什么用成对比较
    用户不是中医专业，做不了"这张是淡白还是淡红"的绝对判断。
    但"两张里哪张更红"是基础颜色判断 —— 门槛低得多，也不会有"标准答案记不住"的问题。

方法
    ① Bradley-Terry 模型：从两两胜负估计每张图的"红度强度"
    ② 与客观特征排序比 Spearman
    ③ ★ 同时比 V_med（亮度）—— 检验人是不是把"暗"当成了"红"

用法
    python scripts/analyze_pairwise.py --ans data/pairwise_answers.csv
"""

import argparse
import csv
import json
import os
from collections import defaultdict

import numpy as np
from scipy.stats import spearmanr

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
PAIRS = os.path.join(ROOT, 'data', 'pairwise_pairs.json')
FEAT = os.path.join(ROOT, 'data', 'tongue_features.csv')
LABELS = os.path.join(ROOT, 'data', 'tcm', 'sign_labels.csv')

KEY_FEATS = ['lab_a_rel', 'redness_rel', 'a_med', 'S_med', 'V_med',
             'b_med', 'H_med', 'glcm_contrast']


def bradley_terry(wins, n_ij, names, iters=500, tol=1e-10):
    """MM 算法估计 BT 强度。wins[i][j]=i 胜 j 的次数；n_ij[(i,j)]=i,j 比较总次数。

    ⚠️ 朴素实现会崩：全输的图强度→0，下一轮 p[i]+p[j] 可能为 0 → 除零 → NaN。
       所以这里做两件事：① 分子加 0.5 平滑；② 每轮下限截断到 EPS。
    """
    EPS = 1e-9
    n = len(names)
    idx = {k: i for i, k in enumerate(names)}
    p = np.ones(n)
    for _ in range(iters):
        new = np.empty(n)
        for i in range(n):
            w = sum(wins[i].values())
            den = 0.0
            for j in range(n):
                if i == j:
                    continue
                tot = n_ij.get((names[i], names[j]), 0) + n_ij.get((names[j], names[i]), 0)
                if tot == 0:
                    continue
                den += tot / (p[i] + p[j])
            new[i] = (w + 0.5) / (den + EPS) if den > 0 else p[i]
        new = np.maximum(new, EPS)
        new = new / new.sum()
        if np.max(np.abs(new - p)) < tol:
            p = new
            break
        p = new
    return {k: float(p[idx[k]]) for k in names}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--ans', default=os.path.join(ROOT, 'data', 'pairwise_answers.csv'))
    ap.add_argument('--pairs', default=PAIRS)
    ap.add_argument('--out', default=os.path.join(ROOT, 'results', 'pairwise.json'))
    args = ap.parse_args()

    with open(args.ans, encoding='utf-8-sig') as f:
        ans = list(csv.DictReader(f))
    done = [r for r in ans if (r.get('choice') or '').strip()]
    if not done:
        raise SystemExit('答案文件里没有有效选择')

    # ---------- 统计胜负 ----------
    wins = defaultdict(lambda: defaultdict(float))
    n_ij = defaultdict(int)
    n_same = 0
    names = set()
    for r in done:
        a, b, c = r['a'].strip(), r['b'].strip(), r['choice'].strip()
        names.update([a, b])
        if c == 'same':
            n_same += 1
            continue
        w, l = (a, b) if c == 'A' else (b, a)
        wins[w][l] += 1
        n_ij[(a, b)] += 1
    names = sorted(names)
    print(f'完成 {len(done)}/{len(ans)} 对 ｜ 覆盖 {len(names)} 张图 ｜ '
          f'「差不多」{n_same} 次（{n_same/max(len(done),1):.1%}）')

    # ---------- BT 强度 ----------
    bt = bradley_terry(wins, n_ij, names)
    order = sorted(names, key=lambda k: -bt[k])
    print(f'\n{"="*66}\n人眼排序（BT 强度，最红在前）\n{"="*66}')
    for i, k in enumerate(order, 1):
        bar = '█' * int(60 * bt[k] / max(bt.values()))
        print(f'{i:2d}. {k:18s} {bt[k]:.4f} {bar}')
    print(f'\n最白的一端: {", ".join(order[-5:])}')

    # ---------- 与客观特征比 ----------
    feat = {r['file']: r for r in csv.DictReader(open(FEAT, encoding='utf-8-sig'))}
    jpg2src = {}
    for r in csv.DictReader(open(LABELS, encoding='utf-8-sig')):
        f_, s_ = (r.get('file') or '').strip(), (r.get('src') or '').strip()
        if f_ and s_:
            jpg2src[f_] = s_

    usable = [k for k in order if jpg2src.get(k) in feat]
    y = np.array([bt[k] for k in usable])
    print(f'\n{"="*66}\n人眼排序 vs 客观特征（n={len(usable)}）\n{"="*66}')
    print(f'{"特征":18s} {"rho":>8s} {"p":>9s}  解读')
    res = {}
    for f_ in KEY_FEATS:
        x = np.array([float(feat[jpg2src[k]][f_]) for k in usable])
        rho, p = spearmanr(x, y)
        if f_ == 'V_med':
            tag = '对照：检验人是否把"暗"当成"红"'
        elif f_ in ('lab_a_rel', 'redness_rel', 'a_med', 'S_med'):
            tag = '红度类 —— 期望正相关'
        else:
            tag = ''
        print(f'{f_:18s} {rho:>+8.3f} {p:>9.5f}  {tag}{"  ★" if p < 0.05 else ""}')
        res[f_] = {'rho': round(float(rho), 4), 'p': round(float(p), 6)}

    # ---------- 与 VLM 比（如果之前跑过） ----------
    vlm_path = os.path.join(ROOT, 'results', 'exp_sign_vlm.json')
    if os.path.exists(vlm_path):
        v = json.load(open(vlm_path, encoding='utf-8'))
        for tag, m in v.get('models', {}).items():
            preds = m.get('preds', [])
            files = v.get('files', [])
            if len(preds) != len(files):
                continue
            print(f'\n[与 VLM 对照] {tag}: 它说「舌淡红」的图，在人眼排序里的位置')
            idx_tanhong = [i for i, p in enumerate(preds) if p == '舌淡红']
            if idx_tanhong:
                ranks = [order.index(files[i]) for i in idx_tanhong
                         if files[i] in order]
                if ranks:
                    print(f'  它判「淡红」{len(idx_tanhong)} 张，'
                          f'在人眼排序中平均位次 {np.mean(ranks):.1f}/{len(order)}'
                          f'（越小越红）')

    with open(args.out, 'w', encoding='utf-8') as f:
        json.dump({'bt': bt, 'order': order, 'n_done': len(done),
                   'n_same': n_same, 'corr': res}, f, ensure_ascii=False, indent=2)
    print(f'\n明细: {args.out}')


if __name__ == '__main__':
    main()
