#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""给「没有掩码」的舌象图补提 44 维特征（用已训好的 U-Net 预测掩码）。

背景
    `data/tongue_features.csv` 只覆盖 BioHit 的 300 张（`1.bmp`…`300.bmp`），
    而 `data/tongue/` 的 14 张（`tongue_01.jpg`…）**从未提过特征** ——
    导致标注工具里标这 14 张也进不了 `tongue_sign_map.py --test`。

本脚本
    ① 用 `results/_seg_best.pt` 预测掩码
    ② 调 `extract_tongue_features.extract()` 提特征
    ③ **追加**到 `tongue_features.csv`（不覆盖原有 300 行）
    ④ 打印「新增图 vs 原有 300 张」的**域差异对比**（Mann-Whitney U）

用法:
    python scripts/extract_features_extra.py
    python scripts/extract_features_extra.py --src data/tongue --glob "*.jpg"
"""

import argparse
import csv
import sys
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from scipy.stats import mannwhitneyu
from torchvision.transforms import functional as TF

HERE = Path(__file__).resolve().parent
BASE = HERE.parent
sys.path.insert(0, str(HERE))

import extract_tongue_features as ex        # noqa: E402
import train_tongue_seg as ts               # noqa: E402

FEAT_CSV = BASE / "data" / "tongue_features.csv"
SEG_CKPT = BASE / "results" / "_seg_best.pt"
MASK_OUT = BASE / "data" / "tongue_mask_pred"


@torch.no_grad()
def predict_mask(model, img_path: Path, dev):
    """返回与 SIZE 同尺寸的二值掩码（np.ndarray, bool）。"""
    img = Image.open(img_path).convert("RGB")
    x = TF.normalize(TF.to_tensor(TF.resize(img, (ts.SIZE[1], ts.SIZE[0]))),
                     [ts.MEAN] * 3, [ts.STD] * 3).unsqueeze(0).to(dev)
    prob = torch.sigmoid(model(x))[0, 0].cpu().numpy()
    return prob > 0.5


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--src', default=str(BASE / 'data' / 'tongue'))
    ap.add_argument('--glob', default='*.jpg')
    ap.add_argument('--feat', default=str(FEAT_CSV))
    ap.add_argument('--ckpt', default=str(SEG_CKPT))
    ap.add_argument('--dry', action='store_true', help='只预测掩码，不写特征表')
    args = ap.parse_args()

    src = Path(args.src)
    imgs = sorted(src.glob(args.glob))
    if not imgs:
        sys.exit(f'没找到图片: {src}/{args.glob}')

    dev = 'cuda' if torch.cuda.is_available() else 'cpu'
    model = ts.UNet(base=32).to(dev).eval()
    model.load_state_dict(torch.load(args.ckpt, map_location=dev))
    print(f'分割模型已载入 ({args.ckpt}) ｜ 设备 {dev}')
    print(f'待处理 {len(imgs)} 张 ｜ 源目录 {src}\n')

    MASK_OUT.mkdir(parents=True, exist_ok=True)
    rows_new, t0 = [], time.time()
    for i, p in enumerate(imgs, 1):
        m = predict_mask(model, p, dev)
        mp = MASK_OUT / (p.stem + '_mask.png')
        Image.fromarray((m * 255).astype(np.uint8)).save(mp)
        f, _ = ex.extract(p, mp)
        f['file'] = p.name
        f['_area'] = float(m.mean())
        rows_new.append(f)
        print(f'  [{i:2d}/{len(imgs)}] {p.name:18s} 掩码占比 {m.mean():.3f} '
              f'({time.time()-t0:.1f}s)')

    if args.dry:
        print('\n--dry：已只生成掩码，未写特征表')
        return

    # ---------- 读原有表 ----------
    with open(args.feat, encoding='utf-8-sig') as f:
        old = list(csv.DictReader(f))
    cols = list(old[0].keys())
    have = {r['file'] for r in old}
    add = [r for r in rows_new if r['file'] not in have]

    # ---------- 追加写回 ----------
    with open(args.feat, 'w', encoding='utf-8-sig', newline='') as f:
        w = csv.DictWriter(f, fieldnames=cols, extrasaction='ignore')
        w.writeheader()
        for r in old:
            w.writerow(r)
        for r in add:
            w.writerow({c: (r['file'] if c == 'file' else
                            (f'{float(r[c]):.6g}' if ex._num(r.get(c)) else ''))
                        for c in cols})
    print(f'\n✅ 追加 {len(add)} 行 → {args.feat}')
    print(f'   原有 {len(old)} 行 → 现共 {len(old) + len(add)} 行')

    # ---------- ★ 域差异对比 ----------
    keys = ['redness_rel', 'lab_a_rel', 'V_med', 'S_med', 'b_med', 'H_med',
            'glcm_contrast', 'area_ratio']
    print(f'\n{"="*66}\n★ 域差异对比：新增组 vs 原有 {len(old)} 张\n{"="*66}')
    print(f'{"特征":16s} {"新增中位":>10s} {"原有中位":>10s} {"delta":>8s} {"p":>10s}')
    for k in keys:
        a = np.array([float(r[k]) for r in add if ex._num(r.get(k))])
        b = np.array([float(r[k]) for r in old if ex._num(r.get(k))])
        if len(a) < 3 or len(b) < 3:
            continue
        d = (sum((x > b).sum() for x in a) - sum((x < b).sum() for x in a)) / (len(a) * len(b))
        p = mannwhitneyu(a, b, alternative='two-sided').pvalue
        flag = '  ⚠️差异显著' if p < 0.05 else ''
        print(f'{k:16s} {np.median(a):>10.4f} {np.median(b):>10.4f} '
              f'{d:>8.3f} {p:>10.5f}{flag}')
    print('\n★ 提示：两批图若来源不同（设备/光源），颜色特征跨域不可比 ——'
          '\n  分析时应分域报告，或只用其中一批。')


if __name__ == '__main__':
    main()
