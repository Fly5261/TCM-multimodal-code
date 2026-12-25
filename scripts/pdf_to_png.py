#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""把 PDF 中含指定关键词的页面渲染成 PNG，方便对照核对。

用法: python scripts/pdf_to_png.py <pdf关键词> <输出前缀> <关键词1> [关键词2 ...]
"""
import glob
import os
import sys

import pymupdf

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PAPERS = os.path.join(ROOT, 'data', 'external', 'papers')


def main():
    pdf_kw, prefix = sys.argv[1], sys.argv[2]
    keys = sys.argv[3:] or ['精力充沛']
    match = [f for f in glob.glob(os.path.join(PAPERS, '*.pdf')) if pdf_kw in os.path.basename(f)]
    if not match:
        print('没找到匹配的 PDF')
        return
    doc = pymupdf.open(match[0])
    if keys[0].startswith('pages='):
        a, b = keys[0][6:].split('-')
        pages = list(range(int(a) - 1, int(b)))
    else:
        pages = [i for i, pg in enumerate(doc) if any(k in pg.get_text() for k in keys)]
    print('命中 PDF 页码:', [p + 1 for p in pages])
    for i in pages:
        pix = doc[i].get_pixmap(dpi=160)
        out = os.path.join(PAPERS, f'{prefix}_PDF{i + 1}.png')
        pix.save(out)
        print('  ->', os.path.basename(out))


if __name__ == '__main__':
    main()
