#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""「望」侧三方对照：人工标注 vs VLM vs 客观特征。

为什么做这个
    「图 → 舌象」这条路需要证明确实可行。三方对照能回答：
      · VLM 看图说的舌色，和人看的一致吗？
      · 44 维客观特征算出来的，和人看的一致吗？
      · 哪个更接近人的判断？

真值 = 人工标注（`data/tcm/sign_labels.csv`，46 张，按国标术语）

用法:
    python scripts/exp_sign_vlm.py --tags qwen3-vl-4b
    python scripts/exp_sign_vlm.py --tags qwen3-vl-4b qwen2.5-vl-3b
"""

import argparse
import csv
import json
import re
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import vlm_common as vc                                             # noqa: E402

BASE = HERE.parent
IMG_DIR = BASE / 'data' / 'tongue60'
LABELS = BASE / 'data' / 'tcm' / 'sign_labels.csv'
FEAT = BASE / 'data' / 'tongue_features.csv'
OUT = BASE / 'results' / 'exp_sign_vlm.json'

CHOICES = [
    ("A", "舌淡白", "比正常更淡、发白，血色少"),
    ("B", "舌淡红", "正常舌色，淡红润泽"),
    ("C", "舌红", "明显偏红"),
    ("D", "舌绛", "深红、暗红"),
    ("E", "舌紫黯", "紫暗、发青"),
]
LAB_OF = {c[0]: c[1] for c in CHOICES}
TYPE_OF = {c[1]: c[0] for c in CHOICES}


def build_prompt() -> str:
    opts = "\n".join(f"{a}. {name}（{tip}）" for a, name, tip in CHOICES)
    return (
        "这是一张舌象照片。请只根据图中舌体的颜色，从下面选项中选一个最符合的：\n\n"
        f"{opts}\n\n"
        "要求：只输出一个字母（A/B/C/D/E），不要输出任何解释或其他文字。"
    )


def parse(out: str):
    """从模型输出里解析选项。优先字母，其次中文关键词。"""
    s = (out or "").strip()
    m = re.search(r"\b([A-E])\b", s.upper())
    if m:
        return LAB_OF[m.group(1)]
    for a, name, _ in CHOICES:
        if name in s:
            return name
    return None


def cohen_kappa(a, b):
    n = len(a)
    if n == 0:
        return float('nan')
    po = sum(1 for x, y in zip(a, b) if x == y) / n
    ca, cb = Counter(a), Counter(b)
    pe = sum((ca[k] / n) * (cb[k] / n) for k in set(ca) | set(cb))
    return (po - pe) / (1 - pe) if pe < 1 else float('nan')


def load_labels():
    lab = {}
    with open(LABELS, encoding='utf-8-sig') as f:
        for r in csv.DictReader(f):
            v = (r.get('舌色') or '').strip()
            f_ = (r.get('file') or '').strip()
            if f_ and v:
                lab[f_] = {'舌色': v, 'src': (r.get('src') or '').strip()}
    return lab


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--tags', nargs='*', default=['qwen3-vl-4b'])
    ap.add_argument('--out', default=str(OUT))
    args = ap.parse_args()

    lab = load_labels()
    imgs = [(f, IMG_DIR / f) for f in sorted(lab) if (IMG_DIR / f).exists()]
    print(f'人工标注 {len(lab)} 张 ｜ 图片存在 {len(imgs)} 张')
    dist = Counter(v['舌色'] for v in lab.values())
    print('人工分布:', dict(dist.most_common()))
    print()

    feat = {r['file']: r for r in csv.DictReader(open(FEAT, encoding='utf-8-sig'))}
    human = [lab[f]['舌色'] for f, _ in imgs]

    # ---------- 特征法：lab_a_rel 最低 15% 判为「舌淡白」 ----------
    keys = [lab[f]['src'] for f, _ in imgs]
    a_vals = np.array([float(feat[k]['lab_a_rel']) for k in keys
                       if k in feat])
    thr = np.percentile(a_vals, 15)
    feat_pred = []
    for f, _ in imgs:
        k = lab[f]['src']
        v = float(feat[k]['lab_a_rel']) if k in feat else np.nan
        feat_pred.append('舌淡白' if v <= thr else '舌淡红')
    print(f'[特征法] lab_a_rel 阈值(P15) = {thr:.4f} → 判「舌淡白」{feat_pred.count("舌淡白")} 张')

    results = {}
    for tag in args.tags:
        specs = [s for s in vc.load_specs([tag])]
        if not specs:
            print(f'  ❌ 找不到模型 {tag}')
            continue
        print(f'\n{"="*70}\n▶ {tag}')
        try:
            ask, cls, free = vc.make_asker(specs[0], max_new_tokens=64)
        except Exception as e:                                   # noqa: BLE001
            print(f'  ❌ 加载失败: {e}')
            continue
        print(f'  已加载 ({cls})')

        preds, raws, t0 = [], [], time.time()
        for i, (f, p) in enumerate(imgs, 1):
            try:
                raw = ask(p, build_prompt())
            except Exception as e:                               # noqa: BLE001
                raw = f'<ERROR {e}>'
            preds.append(parse(raw))
            raws.append(raw)
            if i % 10 == 0 or i == len(imgs):
                print(f'  [{i:3d}/{len(imgs)}]  {time.time()-t0:.0f}s')
        free()
        vc.release()

        ok = [p or '❌未解析' for p in preds]
        acc = sum(1 for a, b in zip(ok, human) if a == b) / len(ok)
        kap = cohen_kappa(ok, human)
        n_valid = sum(1 for p in preds if p)
        print(f'\n  解析成功 {n_valid}/{len(imgs)}')
        print(f'  输出分布: {dict(Counter(ok).most_common())}')
        print(f'  与人工一致率 = {acc:.1%}   κ = {kap:.3f}')

        # 淡白这个二分类
        tp = sum(1 for a, b in zip(ok, human) if a == '舌淡白' and b == '舌淡白')
        fp = sum(1 for a, b in zip(ok, human) if a == '舌淡白' and b != '舌淡白')
        fn = sum(1 for a, b in zip(ok, human) if a != '舌淡白' and b == '舌淡白')
        print(f'  「舌淡白」检出: 真阳 {tp} ｜ 假阳 {fp} ｜ 漏检 {fn}'
              f'（人工共 {sum(1 for h in human if h == "舌淡白")} 张）')

        results[tag] = {
            'n': len(imgs), 'parse_rate': round(n_valid / len(imgs), 3),
            'accuracy': round(acc, 3), 'kappa': round(float(kap), 3),
            'dist': dict(Counter(ok)),
            'tanbai_tp': tp, 'tanbai_fp': fp, 'tanbai_fn': fn,
            'preds': ok, 'raw': raws,
        }

    # ---------- 汇总 ----------
    print(f'\n{"="*70}\n【舌色三方对照】n = {len(imgs)}，真值 = 人工标注\n{"="*70}')
    print(f'{"方法":16s} {"一致率":>8s} {"κ":>8s}  {"淡白 真阳/假阳/漏检":>22s}  输出分布')
    print(f'{"人工(真值)":16s} {"—":>8s} {"—":>8s}  {"—":>22s}  {dict(dist.most_common())}')
    f_tp = sum(1 for a, b in zip(feat_pred, human) if a == '舌淡白' and b == '舌淡白')
    f_fp = sum(1 for a, b in zip(feat_pred, human) if a == '舌淡白' and b != '舌淡白')
    f_fn = sum(1 for a, b in zip(feat_pred, human) if a != '舌淡白' and b == '舌淡白')
    print(f'{"特征法(lab_a_rel)":16s} '
          f'{sum(1 for a,b in zip(feat_pred,human) if a==b)/len(human):>7.1%} '
          f'{cohen_kappa(feat_pred, human):>8.3f}  '
          f'{f"{f_tp}/{f_fp}/{f_fn}":>22s}  {dict(Counter(feat_pred).most_common())}')
    for tag, r in results.items():
        print(f'{tag:16s} {r["accuracy"]:>7.1%} {r["kappa"]:>8.3f}  '
              f'{f"{r["tanbai_tp"]}/{r["tanbai_fp"]}/{r["tanbai_fn"]}":>22s}  '
              f'{dict(Counter(r["dist"]).most_common())}')

    Path(args.out).write_text(json.dumps(
        {'human': human, 'files': [f for f, _ in imgs],
         'feat_pred': feat_pred, 'feat_thr': float(thr), 'models': results},
        ensure_ascii=False, indent=2), encoding='utf-8')
    print(f'\n明细: {args.out}')


if __name__ == '__main__':
    main()
