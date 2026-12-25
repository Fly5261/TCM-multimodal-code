#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""用 PyMuPDF 重新提取 PDF 指定页面的文本（比 pypdf 质量高）。

用法:
  python scripts/reextract_pdf.py <pdf关键词> <页码或-1> [输出文件]
"""
import glob
import os
import sys

import fitz

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PAPERS = os.path.join(ROOT, 'data', 'external', 'papers')


def main():
    kw = sys.argv[1]
    out_path = sys.argv[2] if len(sys.argv) > 2 else '/tmp/reextract.txt'
    match = [f for f in glob.glob(os.path.join(PAPERS, '*.pdf')) if kw in os.path.basename(f)]
    if not match:
        print('没找到匹配的 PDF')
        return
    pdf = match[0]
    doc = fitz.open(pdf)
    print(f'{os.path.basename(pdf)}  共 {len(doc)} 页')

    keys = ['附录三', '精力充沛', '阴囊']
    buf = []
    for i, pg in enumerate(doc):
        t = pg.get_text()
        if any(k in t for k in keys):
            buf.append(f'========== PDF 第 {i + 1} 页 ==========')
            buf.append(t)
    open(out_path, 'w', encoding='utf-8').write('\n'.join(buf))
    print('已写出', out_path, len(buf), '段')


if __name__ == '__main__':
    main()
