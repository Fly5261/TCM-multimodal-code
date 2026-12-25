#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""快速体检：papers/ 下的 PDF 能不能提取中文文本。

用法: python scripts/read_papers.py [--dump 文件名关键词] [--pages 1-3]
"""
import argparse
import glob
import os
import re
import sys

from pypdf import PdfReader

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PAPERS = os.path.join(ROOT, 'data', 'external', 'papers')


def parse_range(s, total):
    m = re.match(r'^(\d+)-(\d+)$', s or '')
    if not m:
        return 0, total
    a, b = int(m.group(1)), int(m.group(2))
    return max(a - 1, 0), min(b, total)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--dump', default=None, help='文件名关键词，打印其正文')
    ap.add_argument('--pages', default=None, help='页码范围，如 1-3')
    args = ap.parse_args()

    files = sorted(glob.glob(os.path.join(PAPERS, '*.pdf')))
    if not files:
        print('papers/ 下没有 PDF')
        return

    for f in files:
        name = os.path.basename(f)
        if args.dump and args.dump not in name:
            continue
        try:
            r = PdfReader(f)
        except Exception as e:  # noqa: BLE001
            print(f'[打不开] {name}: {e}')
            continue
        n = len(r.pages)
        a, b = parse_range(args.pages, n)
        chunks = []
        for i in range(a, b):
            try:
                chunks.append(r.pages[i].extract_text() or '')
            except Exception:  # noqa: BLE001
                chunks.append('')
        full = '\n'.join(chunks)
        cn = len(re.findall(r'[\u4e00-\u9fff]', full))
        print(f'--- {name}')
        print(f'    页数={n}  区间=[{a + 1},{b}]  汉字数={cn}  '
              f'{"✅可提取" if cn > 50 else "❌可能是扫描件"}')
        if args.dump:
            print(full)
            print('=' * 70)


if __name__ == '__main__':
    main()
