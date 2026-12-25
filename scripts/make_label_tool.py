#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""生成舌象标注工具（单文件 HTML，离线可用）。

读 data/tongue60/manifest.json → 生成 <项目根>/标注工具.html

用法:
    python scripts/make_label_tool.py
    python scripts/make_label_tool.py --manifest data/tongue60/manifest.json --out 标注工具.html

配套:
    启动本地服务（避免 file:// 的跨域限制）：
        python -m http.server 8000
    浏览器打开 http://localhost:8000/标注工具.html
"""

import argparse
import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)

HTML = r"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="utf-8">
<title>舌象标注 · 国标术语</title>
<style>
:root{--bg:#14161a;--fg:#e8eaed;--dim:#8b93a1;--line:#2a2f38;--acc:#4c8dff;--ok:#31c48d}
*{box-sizing:border-box}
body{margin:0;background:var(--bg);color:var(--fg);
     font:14px/1.6 system-ui,-apple-system,"Segoe UI","Microsoft YaHei",sans-serif}
header{display:flex;align-items:center;gap:14px;padding:10px 18px;
       border-bottom:1px solid var(--line);background:#181b21;position:sticky;top:0;z-index:9}
h1{font-size:15px;margin:0;font-weight:600}
.hintbar{font-size:12px;color:var(--dim)}
#progress{margin-left:auto;font-size:13px;color:var(--dim)}
#progress b{color:var(--ok)}
main{display:grid;grid-template-columns:1fr 400px;height:calc(100vh - 108px)}
.imgwrap{display:flex;align-items:center;justify-content:center;background:#0d0f12;
         overflow:auto;padding:12px;position:relative}
#pimg{max-width:100%;max-height:100%;cursor:zoom-in}
#pimg.zoom{max-width:none;max-height:none;cursor:zoom-out}
#fname{position:absolute;left:14px;top:10px;font-size:12px;color:var(--dim);
       background:#0d0f12cc;padding:3px 9px;border-radius:5px}
#done{position:absolute;right:14px;top:10px;font-size:12px;color:var(--ok);display:none}
#err{position:absolute;color:#f87171;font-size:13px;text-align:center;display:none;padding:20px}
aside{border-left:1px solid var(--line);overflow:auto;padding:14px 16px}
fieldset{border:1px solid var(--line);border-radius:8px;margin:0 0 12px;padding:8px 12px 10px}
legend{font-size:12px;color:var(--acc);padding:0 6px;font-weight:600}
label{display:flex;align-items:flex-start;gap:8px;padding:4px 6px;border-radius:6px;cursor:pointer}
label:hover{background:#1f242c}
label.on{background:#1d2a3f}
label span{flex:1}
input{margin-top:4px;accent-color:var(--acc);flex:0 0 auto}
.tip{font-size:11px;color:var(--dim);display:block}
k{display:inline-block;background:#232833;border:1px solid var(--line);border-radius:4px;
  padding:0 5px;font-size:11px;color:var(--dim);margin-left:4px;font-family:ui-monospace,monospace}
footer{display:flex;gap:10px;align-items:center;padding:10px 18px;
       border-top:1px solid var(--line);background:#181b21}
button{background:#232833;color:var(--fg);border:1px solid var(--line);border-radius:7px;
       padding:7px 14px;font-size:13px;cursor:pointer}
button:hover{background:#2c3341}
button.pri{background:var(--acc);border-color:var(--acc);color:#fff;font-weight:600}
#pos{margin-left:auto;font-size:12px;color:var(--dim)}
</style>
</head>
<body>
<header>
  <h1>舌象标注 · 国标术语</h1>
  <span class="hintbar">依据《中医体质分类与判定》ZYYXH/T157-2009 §3</span>
  <div id="progress">已标注 <b id="ndone">0</b> / <span id="ntot">0</span></div>
</header>

<main>
  <div class="imgwrap">
    <span id="fname"></span>
    <span id="done">✓ 已标注</span>
    <div id="err">图片加载失败 —— 请用本地服务打开：<br>
      <code>python -m http.server 8000</code> → 访问 <code>http://localhost:8000/标注工具.html</code>
    </div>
    <img id="pimg" alt="">
  </div>
  <aside id="panel"></aside>
</main>

<footer>
  <button id="prev">← 上一张 <k>←</k></button>
  <button id="next">下一张 → <k>→</k></button>
  <button id="clr">清空本张</button>
  <button id="jump">跳到未标注</button>
  <button id="impBtn">导入 CSV</button>
  <input type="file" id="impFile" accept=".csv" style="display:none">
  <button id="export" class="pri">导出 CSV</button>
  <span id="pos"></span>
</footer>

<script>
const IMAGES = __IMAGES__;
const SRC = __SRC__;            // 显示名 -> 特征表里的原始名
const DIR = "__IMGDIR__";
const KEY = "tongue_sign_labels_v2";   // v2：修复写入错行 bug，旧数据作废

const CATS = [
  {key:"舌色", multi:false, keys:["1","2","3","4","5"], opts:[
    ["舌淡白","比正常更淡、发白，血色少"],
    ["舌淡红","正常舌色，淡红润泽"],
    ["舌红","明显偏红"],
    ["舌绛","深红、暗红"],
    ["舌紫黯","紫暗、发青"] ]},
  {key:"苔色", multi:false, keys:["q","w","e"], opts:[
    ["苔白","苔色偏白"],
    ["苔黄","苔色偏黄"],
    ["无苔","几乎看不到舌苔"] ]},
  {key:"苔质", multi:false, legend:"苔质（单选）· 苔色选「无苔」时此项留空", keys:["a","s","d"], opts:[
    ["苔薄","薄，能隐约看到舌体"],
    ["苔厚腻","厚、有油腻感，看不到舌体"],
    ["苔少","极少，舌面光滑少苔"] ]},
  {key:"舌形", multi:true, legend:"舌形（可多选）· 选「无特殊」会清掉其他", keys:["z","x","c","v"], opts:[
    ["舌胖嫩","舌体大而柔嫩、湿润"],
    ["舌瘦","舌体瘦小、薄"],
    ["舌边有齿痕","边缘有牙齿压痕"],
    ["无特殊","形态无明显异常"] ]},
];

let store = {};
try { store = JSON.parse(localStorage.getItem(KEY) || "{}"); } catch(e) { store = {}; }
let idx = 0;

const $ = s => document.querySelector(s);
const cur = () => IMAGES[idx];
const rec = f => (store[f] = store[f] || {});

function save(){ localStorage.setItem(KEY, JSON.stringify(store)); }

// ★ 互斥清理：「无苔」与苔质互斥；「无特殊」与其余舌形互斥
function enforceExclusive(r){
  if (r["苔色"] === "无苔") delete r["苔质"];
  const s = r["舌形"];
  if (Array.isArray(s) && s.includes("无特殊") && s.length > 1) r["舌形"] = ["无特殊"];
}

function buildPanel(){
  const p = $("#panel"); p.innerHTML = "";
  CATS.forEach((c, ci) => {
    const fs = document.createElement("fieldset");
    const lg = document.createElement("legend");
    lg.textContent = c.legend || (c.key + (c.multi ? "（可多选）" : "（单选）"));
    fs.appendChild(lg);
    c.opts.forEach(([val, tip], oi) => {
      const lab = document.createElement("label");
      lab.dataset.cat = c.key; lab.dataset.val = val;
      const inp = document.createElement("input");
      inp.type = c.multi ? "checkbox" : "radio";
      inp.name = c.key; inp.value = val;
      const sp = document.createElement("span");
      sp.innerHTML = val + (c.keys[oi] ? '<k>' + c.keys[oi] + '</k>' : '')
                    + '<span class="tip">' + tip + '</span>';
      lab.appendChild(inp); lab.appendChild(sp);
      inp.addEventListener("change", () => {
        const f = cur();                 // ★ 必须在这里取当前图，不能在 buildPanel 里取
        const r = rec(f);
        if (c.multi) r[c.key] = [...fs.querySelectorAll("input:checked")].map(x => x.value);
        else r[c.key] = inp.value;
        enforceExclusive(r);             // ★ 互斥清理
        save(); paint();
      });
      fs.appendChild(lab);
    });
    p.appendChild(fs);
  });
}

function paint(){
  const f = cur();
  $("#fname").textContent = f + "   (" + (idx+1) + "/" + IMAGES.length + ")";
  $("#pos").textContent = "";
  // 回填选中态
  document.querySelectorAll("#panel label").forEach(lab => {
    const cat = lab.dataset.cat, val = lab.dataset.val, inp = lab.querySelector("input");
    const r = store[f] || {};
    const v = r[cat];
    inp.checked = Array.isArray(v) ? v.includes(val) : (v === val);
    lab.classList.toggle("on", inp.checked);
  });
  // 已标注判定：前三个单选都填了
  const r = store[f] || {};
  const done = CATS.filter(c => !c.multi).every(c => r[c.key]);
  $("#done").style.display = done ? "inline" : "none";
  const n = IMAGES.filter(x => {
    const q = store[x] || {};
    return CATS.filter(c => !c.multi).every(c => q[c.key]);
  }).length;
  $("#ndone").textContent = n;
}

function show(i){
  idx = (i + IMAGES.length) % IMAGES.length;
  const f = cur();
  const im = $("#pimg");
  im.classList.remove("zoom");
  $("#err").style.display = "none";
  im.style.display = "";
  im.onerror = () => { im.style.display = "none"; $("#err").style.display = "block"; };
  im.src = DIR + encodeURIComponent(f);
  paint();
}

$("#pimg").addEventListener("click", e => e.target.classList.toggle("zoom"));
$("#prev").onclick = () => show(idx - 1);
$("#next").onclick = () => show(idx + 1);
$("#clr").onclick = () => { delete store[cur()]; save(); paint(); };
$("#jump").onclick = () => {
  for (let k = 1; k <= IMAGES.length; k++){
    const j = (idx + k) % IMAGES.length;
    const q = store[IMAGES[j]] || {};
    if (!CATS.filter(c => !c.multi).every(c => q[c.key])) { show(j); return; }
  }
  alert("全部已标注 ✓");
};

$("#impBtn").onclick = () => $("#impFile").click();
$("#impFile").addEventListener("change", e => {
  const f = e.target.files[0];
  if (!f) return;
  const rd = new FileReader();
  rd.onload = () => {
    const lines = String(rd.result).replace(/^\ufeff/, "")
                    .split(/\r?\n/).filter(x => x.trim());
    if (lines.length < 2) { alert("文件为空"); return; }
    const head = lines[0].split(",").map(s => s.trim());
    const iFile = head.indexOf("file");
    let n = 0;
    for (let i = 1; i < lines.length; i++) {
      const c = lines[i].split(",");
      const fname = (iFile >= 0 ? c[iFile] : "").trim();
      if (!IMAGES.includes(fname)) continue;
      const r = {};
      for (let j = 0; j < head.length; j++) {
        const h = head[j], v = (c[j] || "").trim();
        if (h === "file" || h === "src" || !v) continue;
        r[h] = (h === "舌形") ? v.split("|").filter(Boolean) : v;
      }
      if (Object.keys(r).length) { store[fname] = r; n++; }
    }
    save(); paint();
    alert("导入 " + n + " 条标注（共 " + IMAGES.length + " 张）");
  };
  rd.readAsText(f, "utf-8");
  e.target.value = "";
});

$("#export").onclick = () => {
  const cats = CATS.map(c => c.key);
  const lines = ["file,src," + cats.join(",")];
  IMAGES.forEach(f => {
    const r = store[f] || {};
    const row = cats.map(c => {
      const v = r[c];
      return Array.isArray(v) ? v.join("|") : (v || "");
    });
    lines.push(f + "," + (SRC[f] || f) + "," + row.join(","));
  });
  const blob = new Blob(["\ufeff" + lines.join("\n")], {type:"text/csv;charset=utf-8"});
  const a = document.createElement("a");
  a.href = URL.createObjectURL(blob);
  a.download = "sign_labels.csv";
  a.click();
  const miss = IMAGES.length - IMAGES.filter(x => {
    const q = store[x] || {}; return CATS.filter(c => !c.multi).every(c => q[c.key]);
  }).length;
  if (miss) setTimeout(() => alert("还有 " + miss + " 张未标完（导出的对应单元格为空）"), 300);
};

document.addEventListener("keydown", e => {
  if (e.target.tagName === "INPUT") return;
  const k = e.key.toLowerCase();
  if (e.key === "ArrowLeft")  { show(idx - 1); e.preventDefault(); return; }
  if (e.key === "ArrowRight") { show(idx + 1); e.preventDefault(); return; }
  for (const c of CATS){
    const oi = c.keys.indexOf(k);
    if (oi < 0) continue;
    const lab = document.querySelector('#panel label[data-cat="' + c.key + '"][data-val="' +
                 c.opts[oi][0] + '"]');
    if (!lab) return;
    const inp = lab.querySelector("input");
    inp.checked = !inp.checked;
    if (!c.multi && inp.checked){
      document.querySelectorAll('#panel input[name="' + c.key + '"]').forEach(x => {
        if (x !== inp) x.checked = false;
      });
    }
    inp.dispatchEvent(new Event("change"));
    return;
  }
});

$("#ntot").textContent = IMAGES.length;
buildPanel();
show(0);
</script>
</body>
</html>
"""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--manifest', default=os.path.join(ROOT, 'data', 'tongue60', 'manifest.json'))
    ap.add_argument('--imgdir', default='data/tongue60/')
    ap.add_argument('--out', default=os.path.join(ROOT, '标注工具.html'))
    ap.add_argument('--exclude-origin', nargs='*', default=['tongue14'],
                    help='排除这些来源。默认排除 tongue14 —— 它与 BioHit 不同域，'
                         'U-Net 分割失败（solidity 0.685 vs 1.00），特征不可用')
    args = ap.parse_args()

    with open(args.manifest, encoding='utf-8') as f:
        m = json.load(f)
    keep = [x for x in m['images'] if x.get('origin') not in args.exclude_origin]
    files = [x['file'] for x in keep]
    src = {x['file']: x.get('src', x['file']) for x in keep}

    html = (HTML
            .replace('__IMAGES__', json.dumps(files, ensure_ascii=False))
            .replace('__SRC__', json.dumps(src, ensure_ascii=False))
            .replace('__IMGDIR__', args.imgdir))
    with open(args.out, 'w', encoding='utf-8') as f:
        f.write(html)

    n_rn = sum(1 for k, v in src.items() if k != v)
    print(f'图片 {len(files)} 张（来自 {os.path.relpath(args.manifest, ROOT)}）')
    print(f'其中 {n_rn} 张是重命名副本（导出时会带上原始名 src 列）')
    if args.exclude_origin:
        print(f'已排除来源: {", ".join(args.exclude_origin)}')
        print(f'  → 剩余 {len(files)} 张全部来自 BioHit，均有 44 维特征')
    print(f'已生成: {args.out}')
    print(f'图片目录(相对): {args.imgdir}')
    print('\n打开方式（推荐本地服务，避免 file:// 跨域）:')
    print(f'  cd {ROOT} && python -m http.server 8000')
    print('  浏览器打开 http://localhost:8000/标注工具.html')


if __name__ == '__main__':
    main()
