#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""提取 Word 97-2003 (.doc) 的正文文本（纯 Python，不需要 Word/LibreOffice）。

原理
    .doc 是 OLE2 复合文档。正文在 `WordDocument` 流里，但**位置由
    `0Table`/`1Table` 流里的 piece table（CLX）描述** ——
    不能简单地取 fcMin..fcMac，那样在有多个 piece 时会漏/乱。
    每个 piece 描述符里的 fc 最高位（bit30）表示该段文字是 8-bit 还是 UTF-16。

用法:
    python scripts/read_doc.py 陈伊轩/开题-陈伊轩.doc
    python scripts/read_doc.py <file.doc> --out /tmp/out.txt
"""

import argparse
import re
import struct
import sys

import olefile


def _pieces(doc: bytes, tbl: bytes):
    """按 CLX(piece table) 解析出 [(fc, is_compressed, n_chars), ...]。"""
    fc_clx, lcb_clx = struct.unpack('<II', doc[0x01A2:0x01AA])
    clx = tbl[fc_clx:fc_clx + lcb_clx]

    # CLX 由若干 Prc(0x01) 后接一个 Pcdt(0x02) 组成
    i, plcpcd = 0, None
    while i < len(clx):
        t = clx[i]
        if t == 0x01:                                   # Prc：跳过
            cb = struct.unpack('<h', clx[i + 1:i + 3])[0]
            i += 3 + cb
        elif t == 0x02:                                 # Pcdt
            lcb = struct.unpack('<I', clx[i + 1:i + 5])[0]
            plcpcd = clx[i + 5:i + 5 + lcb]
            break
        else:
            break
    if plcpcd is None:
        return []

    n = (len(plcpcd) - 4) // 12                         # n+1 个 CP + n 个 PCD
    cps = [struct.unpack('<I', plcpcd[j * 4:j * 4 + 4])[0] for j in range(n + 1)]
    base = (n + 1) * 4
    out = []
    for j in range(n):
        fc = struct.unpack('<I', plcpcd[base + j * 8 + 2: base + j * 8 + 6])[0]
        compressed = bool(fc & 0x40000000)
        fc &= 0x3FFFFFFF
        nchars = cps[j + 1] - cps[j]
        out.append((fc // 2 if compressed else fc, compressed, nchars))
    return out


def read_doc(path: str) -> str:
    ole = olefile.OleFileIO(path)
    doc = ole.openstream('WordDocument').read()
    flags = struct.unpack('<H', doc[0x0A:0x0C])[0]
    which = (flags >> 9) & 1
    tbl_name = '1Table' if which else '0Table'
    if not ole.exists(tbl_name):
        tbl_name = '1Table' if ole.exists('1Table') else '0Table'
    tbl = ole.openstream(tbl_name).read()

    parts = []
    for fc, compressed, nchars in _pieces(doc, tbl):
        if nchars <= 0:
            continue
        if compressed:
            seg = doc[fc:fc + nchars]
            txt = seg.decode('gbk', errors='replace')   # 中文档用 cp936
        else:
            seg = doc[fc:fc + nchars * 2]
            txt = seg.decode('utf-16-le', errors='replace')
        parts.append(txt)

    text = ''.join(parts)
    # Word 用 \r 作段落分隔，\x07 是单元格/段落结束符
    text = text.replace('\x07', '\t').replace('\r', '\n').replace('\x0b', '\n')
    text = text.replace('\x01', '').replace('\x02', '').replace('\x0c', '\n')
    text = re.sub(r'[ \t]+\n', '\n', text)
    text = re.sub(r'\n{3,}', '\n\n', text)
    return text


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('doc')
    ap.add_argument('--out', default=None)
    args = ap.parse_args()

    text = read_doc(args.doc)
    cn = len(re.findall(r'[\u4e00-\u9fff]', text))
    print(f'提取完成：{len(text)} 字符，其中汉字 {cn}', file=sys.stderr)
    if args.out:
        with open(args.out, 'w', encoding='utf-8') as f:
            f.write(text)
        print(f'已写出 {args.out}', file=sys.stderr)
    else:
        print(text)


if __name__ == '__main__':
    main()
