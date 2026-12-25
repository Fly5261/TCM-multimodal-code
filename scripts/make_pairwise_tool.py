#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""生成「哪张的舌头更红」成对比较工具（不涉及任何中医术语）。

为什么这么做
    上一版让用户按国标术语标舌色 —— 失败。用户不是中医专业，做不了"绝对分类"。
    但「两张里哪张颜色更红」是基础颜色判断，不需要任何中医知识。

流程
    ① 按 GT 掩码裁出舌体区域（去背景干扰，否则判断会被周围皮肤/牙齿带走）
    ② 统一缩放到相同高度（避免大小影响判断）
    ③ 随机生成均衡配对（每张出现次数相当），左右位置随机
    ④ 生成单文件 HTML

产出
    data/pairwise/*.jpg            裁剪后的舌体图
    data/pairwise_pairs.json       配对定义
    成对比较工具.html              标注工具
"""

import argparse
import json
import os
from collections import Counter
from pathlib import Path

import numpy as np
from PIL import Image

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
DS = ROOT / 'data/external/TongeImageDataset-master/extracted/TongeImageDataset'
SRC_DIR, MASK_DIR = DS / 'dataset', DS / 'groundtruth/mask'
LABELS = ROOT / 'data/tcm/sign_labels.csv'
OUT_IMG = ROOT / 'data/pairwise'

HTML = r"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="utf-8">
<title>舌色成对比较</title>
<style>
:root{--bg:#14161a;--fg:#e8eaed;--dim:#8b93a1;--line:#2a2f38;--acc:#4c8dff;--ok:#31c48d}
*{box-sizing:border-box}
body{margin:0;background:var(--bg);color:var(--fg);
     font:15px/1.6 system-ui,-apple-system,"Segoe UI","Microsoft YaHei",sans-serif}
header{display:flex;align-items:center;gap:14px;padding:12px 20px;
       border-bottom:1px solid var(--line);background:#181b21}
h1{font-size:16px;margin:0;font-weight:600}
#prog{margin-left:auto;color:var(--dim);font-size:14px}
#prog b{color:var(--ok)}
main{padding:16px 20px 0}
.q{text-align:center;font-size:17px;margin-bottom:14px;color:#cfd6e0}
.q em{color:var(--acc);font-style:normal;font-weight:600}
.pair{display:grid;grid-template-columns:1fr 1fr;gap:18px;max-width:1100px;margin:0 auto}
.card{background:#0d0f12;border:2px solid var(--line);border-radius:12px;
      padding:10px;cursor:pointer;transition:border-color .12s,transform .12s}
.card:hover{border-color:var(--acc);transform:translateY(-2px)}
.card img{width:100%;height:340px;object-fit:contain;display:block;border-radius:8px}
.tag{text-align:center;color:var(--dim);font-size:13px;padding-top:8px}
.tag b{color:var(--acc)}
footer{display:flex;gap:12px;align-items:center;justify-content:center;padding:16px 20px}
button{background:#232833;color:var(--fg);border:1px solid var(--line);border-radius:8px;
       padding:10px 20px;font-size:14px;cursor:pointer}
button:hover{background:#2c3341}
button.pri{background:var(--acc);border-color:var(--acc);color:#fff;font-weight:600}
kbd{background:#2a2f38;border:1px solid var(--line);border-radius:4px;padding:1px 6px;
    font-size:12px;color:var(--dim);margin-left:5px}
.hint{text-align:center;color:var(--dim);font-size:13px;padding-bottom:18px}
</style>
</head>
<body>
<header>
  <h1>舌色成对比较</h1>
  <span style="color:var(--dim);font-size:13px">不需要懂中医 —— 只看哪边颜色更红</span>
  <div id="prog">进度 <b id="done">0</b> / <span id="tot">0</span></div>
</header>

<main>
  <div class="q">哪一张的舌头颜色<em>更红</em>（血色更足）？</div>
  <div class="pair">
    <div class="card" id="cA"><img id="imgA" alt=""><div class="tag">左边 <b>←</b></div></div>
    <div class="card" id="cB"><img id="imgB" alt=""><div class="tag">右边 <b>→</b></div></div>
  </div>
</main>

<footer>
  <button id="undo">撤销 <kbd>Backspace</kbd></button>
  <button id="same">差不多 / 看不出 <kbd>空格</kbd></button>
  <button id="export" class="pri">导出 CSV</button>
</footer>
<div class="hint">键盘：<kbd>←</kbd> 左边更红 ｜ <kbd>→</kbd> 右边更红 ｜ <kbd>空格</kbd> 差不多</div>

<script>
const PAIRS = __PAIRS__;
const DIR = "data/pairwise/";
const KEY = "tongue_pairwise_v1";

let ans = {};
try { ans = JSON.parse(localStorage.getItem(KEY) || "{}"); } catch(e) { ans = {}; }
let hist = [];
let idx = 0;

const $ = s => document.querySelector(s);
const save = () => localStorage.setItem(KEY, JSON.stringify(ans));

function firstUnanswered(from){
  for (let k = 0; k < PAIRS.length; k++){
    const j = (from + k) % PAIRS.length;
    if (!ans[j]) return j;
  }
  return null;
}

function render(){
  const p = PAIRS[idx];
  $("#imgA").src = DIR + encodeURIComponent(p.a);
  $("#imgB").src = DIR + encodeURIComponent(p.b);
  const n = Object.keys(ans).length;
  $("#done").textContent = n;
  $("#tot").textContent = PAIRS.length;
}

function go(k){
  if (k === null) { alert("全部比完了 ✓  点「导出 CSV」"); return; }
  idx = k; render();
}

function record(choice){
  ans[idx] = choice;
  hist.push(idx);
  save();
  const nx = firstUnanswered(idx + 1);
  go(nx);
}

$("#cA").onclick = () => record("A");
$("#cB").onclick = () => record("B");
$("#same").onclick = () => record("same");
$("#undo").onclick = () => {
  const last = hist.pop();
  if (last === undefined) return;
  delete ans[last]; save(); idx = last; render();
};

$("#export").onclick = () => {
  const lines = ["pair,a,b,choice"];
  PAIRS.forEach((p, i) => {
    lines.push([i, p.a, p.b, ans[i] || ""].join(","));
  });
  const blob = new Blob(["\ufeff" + lines.join("\n")], {type:"text/csv;charset=utf-8"});
  const a = document.createElement("a");
  a.href = URL.createObjectURL(blob);
  a.download = "pairwise_answers.csv";
  a.click();
  const miss = PAIRS.length - Object.keys(ans).length;
  if (miss) setTimeout(() => alert("还有 " + miss + " 对没比（导出的对应行为空）"), 300);
};

document.addEventListener("keydown", e => {
  if (e.key === "ArrowLeft")  { record("A"); e.preventDefault(); }
  else if (e.key === "ArrowRight") { record("B"); e.preventDefault(); }
  else if (e.key === " ")     { record("same"); e.preventDefault(); }
  else if (e.key === "Backspace") { $("#undo").click(); e.preventDefault(); }
});

$("#tot").textContent = PAIRS.length;
go(firstUnanswered(0) ?? 0);
</script>
</body>
</html>
"""


def crop_tongue(src_bmp: Path, mask_path: Path, out: Path, pad=12, height=420):
    """按掩码边界框裁出舌体，缩放到指定高度。"""
    rgb = Image.open(src_bmp).convert('RGB')
    m = np.asarray(Image.open(mask_path).convert('L')) > 127
    ys, xs = np.where(m)
    if len(ys) == 0:
        return False
    y0, y1 = max(ys.min() - pad, 0), min(ys.max() + pad, rgb.height)
    x0, x1 = max(xs.min() - pad, 0), min(xs.max() + pad, rgb.width)
    im = rgb.crop((x0, y0, x1, y1))
    w = max(int(im.width * height / im.height), 1)
    im.resize((w, height), Image.LANCZOS).save(out, quality=92)
    return True


def make_pairs(names, rounds, seed):
    """多轮随机排列 + 环上相邻配对 → 每张出现次数几乎相同。"""
    rng = np.random.default_rng(seed)
    seen, pairs = set(), []
    for _ in range(rounds):
        order = list(rng.permutation(names))
        for i in range(0, len(order) - 1, 2):
            a, b = order[i], order[i + 1]
            key = tuple(sorted((a, b)))
            if key in seen:
                continue
            seen.add(key)
            if rng.random() < 0.5:
                a, b = b, a                      # 随机左右位置
            pairs.append({'a': a, 'b': b})
    return pairs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--rounds', type=int, default=4, help='配对轮数（每轮 23 对）')
    ap.add_argument('--seed', type=int, default=20261013)
    ap.add_argument('--out', default=str(ROOT / '成对比较工具.html'))
    args = ap.parse_args()

    import csv
    rows = list(csv.DictReader(open(LABELS, encoding='utf-8-sig')))
    items = [(r['file'].strip(), r['src'].strip()) for r in rows
             if (r.get('file') or '').strip() and (r.get('src') or '').strip()]
    print(f'标注表里 {len(items)} 张')

    OUT_IMG.mkdir(parents=True, exist_ok=True)
    ok = []
    for f, s in items:
        bmp, msk = SRC_DIR / s, MASK_DIR / s
        if not (bmp.exists() and msk.exists()):
            print(f'  ⚠️ 缺文件: {s}')
            continue
        if crop_tongue(bmp, msk, OUT_IMG / f):
            ok.append(f)
    print(f'裁剪成功 {len(ok)} 张 → {OUT_IMG}')

    pairs = make_pairs(ok, args.rounds, args.seed)
    cnt = Counter()
    for p in pairs:
        cnt[p['a']] += 1
        cnt[p['b']] += 1
    print(f'生成 {len(pairs)} 对 ｜ 每张出现次数 min={min(cnt.values())} '
          f'max={max(cnt.values())} 均值={np.mean(list(cnt.values())):.1f}')

    (ROOT / 'data' / 'pairwise_pairs.json').write_text(
        json.dumps(pairs, ensure_ascii=False, indent=1), encoding='utf-8')

    (ROOT / '成对比较工具.html').write_text(
        HTML.replace('__PAIRS__', json.dumps(pairs, ensure_ascii=False)),
        encoding='utf-8')
    print(f'已生成: {args.out}')
    print(f'\n打开: python -m http.server 8123 → '
          f'http://localhost:8123/%E6%88%90%E5%AF%B9%E6%AF%94%E8%BE%83%E5%B7%A5%E5%85%B7.html')


if __name__ == '__main__':
    main()
