#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""摸底：公开中医语料里到底有多少「体质 → 调理」可用素材。

只做抽取与计数，不做任何医学结论。
产出 data/tcm/corpus_constitution_hits.txt
"""
import collections
import json
import os

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CORP = os.path.join(ROOT, 'data', 'external', 'tcm_corpus')
OUT = os.path.join(ROOT, 'data', 'tcm', 'corpus_constitution_hits.txt')

TYPES = ['平和质', '气虚质', '阳虚质', '阴虚质', '痰湿质', '湿热质', '血瘀质', '气郁质', '特禀质']
METHODS = ['艾灸', '艾草', '灸法', '推拿', '按摩', '刮痧', '拔罐', '针刺', '针灸', '穴位', '经络', '足三里']
THEMES = ['体质调理', '调体', '调理', '调养', '养生']


def load(path):
    if not os.path.exists(path):
        return []
    with open(path, encoding='utf-8') as f:
        d = json.load(f)
    if isinstance(d, list):
        out = []
        for x in d:
            if isinstance(x, dict):
                out.append(x.get('text') or x.get('content') or x.get('input') or '')
            else:
                out.append(str(x))
        return out
    return []


def main():
    rows = []
    for fn in ['tcm_pretrain.json', 'hwtcm.json']:
        got = load(os.path.join(CORP, fn))
        print(f'{fn}: {len(got)} 条')
        rows += got

    type_cnt = collections.Counter()
    method_cnt = collections.Counter()
    theme_cnt = collections.Counter()
    for t in rows:
        for k in TYPES:
            if k in t:
                type_cnt[k] += 1
        for k in METHODS:
            if k in t:
                method_cnt[k] += 1
        for k in THEMES:
            if k in t:
                theme_cnt[k] += 1

    # 高价值片段：同时提到「体质」和（调理类词 或 具体方法）
    hits = [t for t in rows if ('体质' in t) and any(m in t for m in METHODS + THEMES[:-1])]
    # 更严格：明确出现九种体质某一种 + 调理/方法
    strict = [t for t in hits if any(k in t for k in TYPES)]

    buf = []
    buf.append(f'语料总条目: {len(rows)}')
    buf.append('')
    buf.append('[体质词频]')
    for k in TYPES:
        buf.append(f'  {k}: {type_cnt[k]}')
    buf.append('')
    buf.append('[方法词频]')
    for k in METHODS:
        buf.append(f'  {k}: {method_cnt[k]}')
    buf.append('')
    buf.append('[主题词频]')
    for k in THEMES:
        buf.append(f'  {k}: {theme_cnt[k]}')
    buf.append('')
    buf.append(f'宽松命中（含"体质"且含调理/方法）: {len(hits)}')
    buf.append(f'严格命中（还须出现九种体质之一）: {len(strict)}')
    buf.append('')
    buf.append('=' * 60)
    buf.append('严格命中的片段（前 60 条，每条截断 900 字）')
    buf.append('=' * 60)
    seen = set()
    n = 0
    for t in strict:
        key = t[:120]
        if key in seen:
            continue
        seen.add(key)
        n += 1
        if n > 60:
            break
        buf.append('')
        buf.append(f'--- #{n} ---')
        buf.append(t[:900].replace('\n', ' '))

    with open(OUT, 'w', encoding='utf-8') as f:
        f.write('\n'.join(buf))
    print('写出:', OUT)
    print('strict hits =', len(strict))


if __name__ == '__main__':
    main()
