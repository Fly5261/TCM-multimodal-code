#!/usr/bin/env python3
"""伪标注流水线 —— 用 VLM 自动生成舌象描述，产出 SFT 训练数据。

背景（见 舌象多模态/文档/下一步规划.md §1.4）：
  「颜色规则造标签」已被实测证伪（300 张图 2 类分离度仅 1.59，
  与亮度相关 r=0.436）→ 数据来源改走伪标注。

标注器选型依据（本项目第5章结论，不是拍脑袋）：
  4 个模型的负控幻觉率 —— Qwen3-VL-4B 0.000 < InternVL3-8B 0.035
                        < Qwen2.5-VL-3B 0.058 < Qwen2.5-VL-7B 0.547
  → 选幻觉率最低的 Qwen3-VL-4B。

★ 关键设计：伪标注用的 prompt 与第5章评测【完全一致】（从 run_probe 导入），
  因此微调后的模型可以直接套用已有指标做「改进前 vs 改进后」对比，
  也能复用第6章的负控微调格式。

产出（默认写到 data/pseudo/）：
  <tag>_labels.jsonl    逐图完整记录（原始输出 + 解析字段）—— 审计与统计
  <tag>_sft.jsonl       LLaMA-Factory sharegpt 格式 —— 供微调
  <tag>_audit.csv       抽检表
  <tag>_audit.png       抽检拼图（中文标注，供人工核对）

⚠️ 判据：如果「舌质颜色」分布塌成单一类别（如全答"淡红"），
   说明伪标注和颜色规则一样失败 —— 必须换标注器或改 prompt，不要硬上。

用法：
  python scripts/run_pseudo_label.py --limit 8              # 冒烟测试
  python scripts/run_pseudo_label.py                        # 全量 300 张
  python scripts/run_pseudo_label.py --resume               # 断点续跑
  python scripts/run_pseudo_label.py --src <别的目录> --tag xxx
"""

import argparse
import json
import re
import sys
import time
from collections import Counter
from pathlib import Path

import torch
from PIL import Image, ImageDraw, ImageFont

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from run_probe import BASE, FIELDS, IMG_EXT, PROMPT, info_metrics, parse  # noqa: E402
from run_benchmark import load_model                                      # noqa: E402

DEFAULT_MODEL = "/workspace/test/model/Qwen3-VL-4B-Instruct"
DEFAULT_SRC = (BASE / "data/external/TongeImageDataset-master"
               / "extracted/TongeImageDataset/dataset")
DEFAULT_OUT = BASE / "data/pseudo"

# 合法取值（用于把模型输出规整成受控词表；★ 长的写前面，避免"红"抢先匹配"淡红"）
ALLOWED = {
    "是否为舌象照片": ["无法判断", "是", "否"],
    "舌质颜色": ["无法判断", "淡白", "淡红", "青紫", "绛", "红"],
    "舌体形态": ["无法判断", "正常", "胖大", "瘦薄", "齿痕", "裂纹", "瘀点"],
    "舌苔颜色": ["无法判断", "灰黑", "无苔", "白", "黄"],
    "舌苔质地": ["无法判断", "剥落", "腻", "腐", "薄", "厚"],
}

FONT_PATH = "/usr/share/fonts/truetype/wqy/wqy-zenhei.ttc"


# ---------------------------------------------------------------- 工具

def natural_key(p: Path):
    """数值排序：1.bmp, 2.bmp, ... 10.bmp（而不是 1, 10, 100）"""
    m = re.search(r"(\d+)", p.stem)
    return (int(m.group(1)) if m else 10 ** 9, p.name)


def list_images(folder: Path):
    if not folder.is_dir():
        return []
    return sorted((p for p in folder.iterdir() if p.suffix.lower() in IMG_EXT),
                  key=natural_key)


def normalize(fields: dict) -> dict:
    """把解析出的字段规整到受控词表，顺带清掉括号注释和多余标点。"""
    out = {}
    for name, v in fields.items():
        if not v:
            out[name] = None
            continue
        v = re.sub(r"[（(][^）)]*[）)]", "", str(v)).strip(" 　,，。;；、" + '"\'')
        if name in ALLOWED:
            hit = next((a for a in ALLOWED[name] if a in v), None)
            if hit:
                v = hit
        out[name] = v or None
    return out


def wrap_cjk(s: str, n: int) -> str:
    """中文按字数硬折行（textwrap 对无空格中文无效）。"""
    return "\n".join(s[i:i + n] for i in range(0, len(s), n))


# ---------------------------------------------------------------- 推理

def make_runner(model_path: str):
    proc, model, cls_name = load_model(model_path)

    def run(img_path: Path) -> str:
        image = Image.open(img_path).convert("RGB")
        messages = [{"role": "user",
                     "content": [{"type": "image"}, {"type": "text", "text": PROMPT}]}]
        try:
            text = proc.apply_chat_template(messages, tokenize=False,
                                            add_generation_prompt=True)
            inputs = proc(text=[text], images=[image], return_tensors="pt").to(model.device)
        except Exception:                      # 退路：部分 processor 只认 <image>
            text = f"<image>\n{PROMPT}"
            inputs = proc(text=[text], images=[image], return_tensors="pt").to(model.device)
        with torch.no_grad():
            gen = model.generate(**inputs, max_new_tokens=256, do_sample=False)
        gen = gen[:, inputs["input_ids"].shape[1]:]
        return proc.batch_decode(gen, skip_special_tokens=True)[0].strip()

    return run, cls_name


# ---------------------------------------------------------------- 训练样本

ANSWER_TEMPLATE = ("1. 是否为舌象照片：{}\n"
                   "2. 舌质颜色：{}\n"
                   "3. 舌体形态：{}\n"
                   "4. 舌苔颜色：{}\n"
                   "5. 舌苔质地：{}\n"
                   "6. 综合描述：{}")


def to_answer(f: dict) -> str | None:
    """把字段拼成训练目标（格式与第5章评测一致）。关键字段缺失则不产出样本。"""
    if not all(f.get(k) for k in ("舌质颜色", "舌体形态", "舌苔颜色", "舌苔质地")):
        return None
    return ANSWER_TEMPLATE.format(
        f.get("是否为舌象照片") or "无法判断",
        f["舌质颜色"], f["舌体形态"], f["舌苔颜色"], f["舌苔质地"],
        f.get("综合描述") or "无法判断")


# ---------------------------------------------------------------- 抽检图

def draw_audit(rows: list, out_png: Path, cols: int = 4, cell_w: int = 232):
    if not rows:
        return
    img_h = int(cell_w * 3 / 4)          # 4:3
    txt_h = 122
    cell_h = img_h + txt_h
    n_rows = (len(rows) + cols - 1) // cols
    sheet = Image.new("RGB", (cols * cell_w, n_rows * cell_h), "white")
    d = ImageDraw.Draw(sheet)
    f_id = ImageFont.truetype(FONT_PATH, 15)
    f_tx = ImageFont.truetype(FONT_PATH, 13)

    for i, r in enumerate(rows):
        cx, cy = (i % cols) * cell_w, (i // cols) * cell_h
        try:
            thumb = Image.open(r["_path"]).convert("RGB").resize((cell_w, img_h))
            sheet.paste(thumb, (cx, cy))
        except Exception:
            d.rectangle([cx, cy, cx + cell_w, cy + img_h], fill="#ddd")
        d.rectangle([cx, cy, cx + cell_w - 1, cy + img_h - 1], outline="#999")

        f = r.get("_fields") or {}
        lines = [
            f"#{r['_idx']:03d}  {r['file']}",
            f"是否舌象 {f.get('是否为舌象照片') or '?'}   舌质 {f.get('舌质颜色') or '?'}",
            f"舌形 {f.get('舌体形态') or '?'}   苔色 {f.get('舌苔颜色') or '?'}"
            f"   苔质 {f.get('舌苔质地') or '?'}",
            wrap_cjk(f.get("综合描述") or "（无综合描述）", 17),
        ]
        y = cy + img_h + 3
        for j, ln in enumerate(lines):
            font = f_id if j == 0 else f_tx
            fill = "#c00" if (j == 1 and f.get("是否为舌象照片") == "否") else "#111"
            for k, sub in enumerate(ln.split("\n")):
                d.text((cx + 4, y), sub, font=font, fill=fill)
                y += font.size + 3
            y += 1
    sheet.save(out_png)


# ---------------------------------------------------------------- 统计

def report(rows: list, tag: str):
    ok = [r for r in rows if r.get("_fields", {}).get("舌质颜色")]
    usable = [r for r in rows if to_answer(r["_fields"])]
    print("\n" + "=" * 74)
    print(f"【伪标注结果 · {tag}】")
    print(f"  总图数        : {len(rows)}")
    print(f"  解析出舌质颜色: {len(ok)}  ({len(ok)/max(len(rows),1):.1%})")
    print(f"  可作训练样本  : {len(usable)}  ({len(usable)/max(len(rows),1):.1%})"
          f"   ← 4 个关键字段齐全且非空")
    if rows:
        errs = [r for r in rows if str(r.get("raw", "")).startswith("<ERROR")]
        if errs:
            print(f"  ⚠️ 推理报错    : {len(errs)}")

    print("\n  字段分布：")
    collapse = []
    for name in FIELDS[:5]:
        vals = [r["_fields"].get(name) for r in rows if r.get("_fields")]
        c = Counter(v for v in vals if v)
        if not c:
            continue
        top, cnt = c.most_common(1)[0]
        share = cnt / sum(c.values())
        flag = ""
        if share > 0.75:
            flag = "  ⚠️ 塌陷"
            collapse.append(name)
        print(f"    {name:16s} 唯一值={len(c):2d}  最高占比={share:5.1%}"
              f"  分布={dict(c.most_common(6))}{flag}")

    print("\n  判据：")
    if collapse:
        print(f"    ❌ {'/'.join(collapse)} 出现塌陷 → 伪标注同样失败")
        print("       需换标注器或改 prompt，不要硬上")
        print("       （形态与「颜色规则造标签」的失败一致：没有区分度）")
    else:
        print("    ✅ 各字段均未塌成单一类别 → 标签有区分度，可进入微调")
    print("=" * 74)


# ---------------------------------------------------------------- 主流程

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--src", default=str(DEFAULT_SRC))
    ap.add_argument("--out-dir", default=str(DEFAULT_OUT))
    ap.add_argument("--tag", default="biohit300")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--resume", action="store_true", help="跳过 labels.jsonl 里已有的图")
    ap.add_argument("--audit-n", type=int, default=24)
    args = ap.parse_args()

    src, out = Path(args.src), Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    labels_p = out / f"{args.tag}_labels.jsonl"

    files = list_images(src)
    if args.limit:
        files = files[:args.limit]
    if not files:
        print(f"❌ 源目录没有图片: {src}")
        return

    done = {}
    if args.resume and labels_p.is_file():
        for line in labels_p.read_text(encoding="utf-8").splitlines():
            try:
                r = json.loads(line)
                done[r["file"]] = r
            except Exception:
                pass
        print(f"↻ 续跑：已有 {len(done)} 条记录")

    todo = [p for p in files if p.name not in done]
    print(f"源目录 : {src}")
    print(f"标注器 : {args.model}")
    print(f"待标注 : {len(todo)} 张（共 {len(files)} 张）")
    if not todo:
        print("✓ 全部已完成")

    rows = list(done.values())
    if todo:
        runner, cls_name = make_runner(args.model)
        print(f"已加载 : {cls_name}\n")
        t0 = time.time()
        with labels_p.open("a", encoding="utf-8") as fo:
            for i, p in enumerate(todo, 1):
                try:
                    raw = runner(p)
                except Exception as e:
                    raw = f"<ERROR: {e}>"
                rec = {"file": p.name,
                       "raw": raw,
                       "fields": normalize(parse(raw)),
                       **info_metrics(p)}
                rec["_fields"] = rec["fields"]        # 便于 report/draw 复用
                fo.write(json.dumps(rec, ensure_ascii=False) + "\n")
                fo.flush()
                rows.append(rec)
                el = time.time() - t0
                print(f"[{i:3d}/{len(todo)}] {p.name:12s} "
                      f"舌质={str(rec['fields'].get('舌质颜色')):6s} "
                      f"苔色={str(rec['fields'].get('舌苔颜色')):6s} "
                      f"({el:.0f}s, 均 {el/i:.2f}s/张)")

    # 统一补内部键（续跑时也要补，故放在 if todo 之外）
    idx_map = {p.name: i + 1 for i, p in enumerate(files)}
    for r in rows:
        r["_fields"] = r.get("fields") or r.get("_fields") or {}
        r["_path"] = src / r["file"]
        r["_idx"] = idx_map.get(r["file"], 0)

    report(rows, args.tag)

    # ---------- 导出图片副本（LLaMA-Factory 按 media_dir 相对路径找图）----------
    img_dir = out / args.tag
    img_dir.mkdir(parents=True, exist_ok=True)
    for r in rows:
        dst = img_dir / (Path(r["file"]).stem + ".jpg")
        if not dst.is_file():
            try:
                Image.open(src / r["file"]).convert("RGB").save(dst, quality=92)
            except Exception as e:
                print(f"⚠️ 导出失败 {r['file']}: {e}")
    print(f"✅ 图片副本 : {img_dir}")

    # ---------- 产出 SFT 数据 ----------
    sft_p = out / f"{args.tag}_sft.jsonl"
    n_ok = 0
    with sft_p.open("w", encoding="utf-8") as fo:
        for r in rows:
            ans = to_answer(r.get("fields") or r.get("_fields") or {})
            if not ans:
                continue
            fo.write(json.dumps({
                "messages": [
                    {"role": "user", "content": "<image>请观察这张舌象照片并按结构描述。"},
                    {"role": "assistant", "content": ans},
                ],
                "images": [f"{args.tag}/{Path(r['file']).stem}.jpg"],
                "_meta": {"source": "pseudo-label",
                          "annotator": Path(args.model).name,
                          "prompt": "run_probe.PROMPT（与第5章评测一致）"},
            }, ensure_ascii=False) + "\n")
            n_ok += 1
    print(f"\n✅ SFT 数据 : {sft_p}  ({n_ok} 条)")

    # ---------- 抽检 ----------
    usable = [r for r in rows if to_answer(r.get("fields") or {})]
    pool = usable or rows
    if pool:
        step = max(len(pool) // args.audit_n, 1)
        sample = pool[::step][:args.audit_n]
        for r in sample:
            r.setdefault("_path", src / r["file"])
            r.setdefault("_fields", r.get("fields") or {})
            r.setdefault("_idx", 0)
        png = out / f"{args.tag}_audit.png"
        draw_audit(sample, png)
        csv_p = out / f"{args.tag}_audit.csv"
        with csv_p.open("w", encoding="utf-8-sig") as fo:
            fo.write("序号,文件," + ",".join(FIELDS) + ",原始输出\n")
            for r in sample:
                f = r["_fields"]
                cells = [str(f.get(k) or "").replace(",", "，") for k in FIELDS]
                fo.write(f"{r['_idx']},{r['file']}," + ",".join(cells)
                         + "," + r["raw"].replace("\n", " ").replace(",", "，") + "\n")
        print(f"✅ 抽检拼图 : {png}  ({len(sample)} 张)")
        print(f"✅ 抽检表   : {csv_p}")
        print(f"\n👉 打开 {png} 人工核对：看标签是否与图像相符"
              f"（抽检通过率需 ≥ 80% 才能进微调）")


if __name__ == "__main__":
    main()
