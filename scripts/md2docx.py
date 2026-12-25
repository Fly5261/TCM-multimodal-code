#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Markdown → Word（面向中文学位开题报告排版）

特性：
  · 去掉 emoji（正式文档不需要）
  · 把 mermaid / ASCII 流程图渲染成 PNG 再插入（Word 不认 mermaid）
  · 表格 → Word 原生表格（带表头底色）
  · 中文宋体 / 标题黑体 / 西文 Times New Roman
  · 首行缩进 2 字符、1.5 倍行距、A4 页边距

用法:
    python scripts/md2docx.py 输入.md 输出.docx
"""
import re
import subprocess
import sys
from pathlib import Path

from docx import Document
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Pt, RGBColor

PROJ = Path(__file__).resolve().parent.parent
FIGDIR = PROJ / "results" / "figs"

CN_BODY, CN_HEAD, EN_FONT = "宋体", "黑体", "Times New Roman"
DOT_FONT = "WenQuanYi Zen Hei"

# 两套排版方案（按学校模板）
#   kt = 开题报告； zs = 文献综述
PROFILES = {
    "kt": {
        "margins": (2.5, 3.0, 2.5, 2.5),          # 上 左 下 右 cm
        "head": {1: 18, 2: 15, 3: 13.5, 4: 12},
        "head_cn": CN_HEAD,
        "ref_size": 12,
    },
    "zs": {
        "margins": (2.5, 2.5, 2.5, 2.5),          # 四边 2.5cm
        "head": {1: 18, 2: 12, 3: 12, 4: 12},     # 仅题目小二，其余小四加粗
        "head_cn": CN_BODY,                       # 模板要求“字体全部用宋体简体”
        "ref_size": 10.5,                         # 参考文献条目五号
    },
}

# 去掉会破坏正式排版的符号（保留 ★ ☆ 等中文常用符号）
STRIP = "✅❌⚠️⭐🔴🟡🟢📌🎯💡🔍📊📋📎✨⬜🟥🟨"

# ────────────────────────────── 流程图 ──────────────────────────────
DIAGRAMS = {
    "fig1_arch": r"""
digraph G {
  rankdir=LR;
  graph [fontname="WenQuanYi Zen Hei", dpi=200, pad=0.3];
  node  [shape=box, style="rounded,filled", fillcolor="#EAF2FB",
         fontname="WenQuanYi Zen Hei", fontsize=12, margin="0.18,0.10"];
  edge  [fontname="WenQuanYi Zen Hei", color="#5A7A9A"];

  img [label="舌象图片"];
  seg [label="U-Net\n舌体分割"];
  vlm [label="VLM\n结构化舌象描述"];
  txt [label="文字症状\n（问诊）"];
  map [label="结构化问卷\n映射"];
  fus [label="体质辨识\n→ 调理方向\n（不含方剂）", fillcolor="#FDECEA"];
  warn[label="可信度提示\n+ 证据强度标注", shape=note, fillcolor="#FFF6E5"];

  img -> seg -> vlm -> fus;
  txt -> map -> fus;
  fus -> warn [style=dashed];
}
""",
    "fig2_route": r"""
digraph G {
  rankdir=TB;
  graph [fontname="WenQuanYi Zen Hei", dpi=200, pad=0.3];
  node  [shape=box, style="rounded,filled", fillcolor="#EAF2FB",
         fontname="WenQuanYi Zen Hei", fontsize=12, margin="0.20,0.12"];
  edge  [color="#5A7A9A"];

  A [label="第3章  评测体系构建\n指标体系 + 数据设计 + 人类基线"];
  B [label="第4章  实证研究\n8~10 个 VLM 横向对比 + 机制分析"];
  C [label="第5章  缓解方法\nPrompt 优化 / 负控微调"];
  D [label="第6章  系统原型\n望诊数字化 + 辨证链路 + 可信度提示"];

  A -> B -> C -> D;
}
""",
}


def build_diagrams() -> dict:
    """用 graphviz 把流程图渲染成 PNG，返回 {名字: 路径}"""
    FIGDIR.mkdir(parents=True, exist_ok=True)
    out = {}
    for name, src in DIAGRAMS.items():
        dot = FIGDIR / f"{name}.dot"
        png = FIGDIR / f"{name}.png"
        dot.write_text(src, encoding="utf-8")
        r = subprocess.run(["dot", "-Tpng", "-Gdpi=200", str(dot), "-o", str(png)],
                           capture_output=True, text=True)
        if r.returncode != 0:
            raise RuntimeError(f"graphviz 失败: {r.stderr}")
        out[name] = png
        print(f"  图已生成: {png.relative_to(PROJ)}  ({png.stat().st_size // 1024} KB)")
    return out


# ────────────────────────────── 文本处理 ──────────────────────────────
def clean(text: str) -> str:
    for ch in STRIP:
        text = text.replace(ch, "")
    return re.sub(r"[ \t]{2,}", " ", text).strip()


def set_run(run, *, cn=CN_BODY, en=EN_FONT, size=12, bold=False,
            italic=False, color=None, mono=False):
    run.font.name = "Consolas" if mono else en
    run.font.size = Pt(size)
    run.font.bold = bold
    run.font.italic = italic
    if color:
        run.font.color.rgb = color
    rpr = run._element.get_or_add_rPr()
    rpr.rFonts.set(qn("w:eastAsia"), cn)


BOLD_RE = re.compile(r"(\*\*.+?\*\*|`[^`]+`)")


def add_rich(par, text, *, cn=CN_BODY, size=12, color=None, bold_all=False):
    """处理 **粗体** 与 `代码`"""
    for seg in BOLD_RE.split(text):
        if not seg:
            continue
        if seg.startswith("**") and seg.endswith("**"):
            set_run(par.add_run(clean(seg[2:-2])), cn=cn, size=size,
                    bold=True, color=color)
        elif seg.startswith("`") and seg.endswith("`"):
            set_run(par.add_run(seg[1:-1]), cn=cn, size=size - 0.5,
                    color=RGBColor(0x55, 0x55, 0x55), mono=True)
        else:
            set_run(par.add_run(clean(seg)), cn=cn, size=size,
                    bold=bold_all, color=color)


def shade(cell, hexcolor):
    el = OxmlElement("w:shd")
    el.set(qn("w:val"), "clear")
    el.set(qn("w:fill"), hexcolor)
    cell._tc.get_or_add_tcPr().append(el)


# ────────────────────────────── 主转换 ──────────────────────────────
def md_to_docx(md_path: Path, out_path: Path, figs: dict, profile: str = "kt"):
    cfg = PROFILES[profile]
    lines = md_path.read_text(encoding="utf-8").split("\n")
    doc = Document()

    sec = doc.sections[0]
    top, left, bottom, right = cfg["margins"]
    sec.top_margin, sec.left_margin = Cm(top), Cm(left)
    sec.bottom_margin, sec.right_margin = Cm(bottom), Cm(right)

    normal = doc.styles["Normal"]
    normal.font.name = EN_FONT
    normal.font.size = Pt(12)
    normal.element.rPr.rFonts.set(qn("w:eastAsia"), CN_BODY)
    normal.paragraph_format.line_spacing = 1.5

    # 标题样式
    for lvl, size in cfg["head"].items():
        st = doc.styles[f"Heading {lvl}"]
        st.font.name = EN_FONT
        st.font.size = Pt(size)
        st.font.bold = True
        st.font.color.rgb = RGBColor(0, 0, 0)
        st.element.rPr.rFonts.set(qn("w:eastAsia"), cfg["head_cn"])
        st.paragraph_format.space_before = Pt(12 if lvl > 1 else 6)
        st.paragraph_format.space_after = Pt(6)
        st.paragraph_format.line_spacing = 1.5

    # 代码块 → 图片（按出现顺序）
    code_imgs = [figs["fig1_arch"], figs["fig2_route"]]
    code_idx = 0
    in_refs = False

    i = 0
    n = len(lines)
    while i < n:
        raw = lines[i]
        line = raw.rstrip()
        s = line.strip()

        # 空行
        if not s:
            i += 1
            continue

        # 分隔线
        if re.fullmatch(r"(-{3,}|\*{3,}|_{3,})", s):
            i += 1
            continue

        # 代码块
        if s.startswith("```"):
            j = i + 1
            while j < n and not lines[j].strip().startswith("```"):
                j += 1
            if code_idx < len(code_imgs):
                p = doc.add_paragraph()
                p.alignment = WD_ALIGN_PARAGRAPH.CENTER
                p.add_run().add_picture(str(code_imgs[code_idx]), width=Cm(15))
                code_idx += 1
            i = j + 1
            continue

        # 表格
        if s.startswith("|") and i + 1 < n and re.match(r"^\|[\s:|-]+\|$", lines[i + 1].strip()):
            header = [c.strip() for c in s.strip("|").split("|")]
            j = i + 2
            rows = []
            while j < n and lines[j].strip().startswith("|"):
                rows.append([c.strip() for c in lines[j].strip().strip("|").split("|")])
                j += 1

            tbl = doc.add_table(rows=1, cols=len(header))
            tbl.style = "Table Grid"
            tbl.alignment = WD_TABLE_ALIGNMENT.CENTER
            for k, h in enumerate(header):
                cell = tbl.rows[0].cells[k]
                cell.text = ""
                p = cell.paragraphs[0]
                p.alignment = WD_ALIGN_PARAGRAPH.CENTER
                p.paragraph_format.line_spacing = 1.15
                add_rich(p, h, cn=CN_HEAD, size=10.5, bold_all=True)
                shade(cell, "DCE6F1")
            for row in rows:
                cells = tbl.add_row().cells
                for k in range(len(header)):
                    txt = row[k] if k < len(row) else ""
                    p = cells[k].paragraphs[0]
                    p.paragraph_format.line_spacing = 1.15
                    add_rich(p, txt, size=10.5)
            doc.add_paragraph()
            i = j
            continue

        # 标题
        m = re.match(r"^(#{1,4})\s+(.*)$", s)
        if m:
            lvl, txt = len(m.group(1)), clean(m.group(2))
            h = doc.add_heading("", level=lvl)
            if lvl == 1:
                h.alignment = WD_ALIGN_PARAGRAPH.CENTER
            add_rich(h, txt, cn=cfg["head_cn"], size=cfg["head"][lvl],
                     bold_all=True)
            if "参考文献" in txt:
                in_refs = True
            i += 1
            continue

        # 综述：姓名行（四号加粗居中）
        if profile == "zs" and re.match(r"^\*{0,2}(研究生|姓名)", s):
            p = doc.add_paragraph()
            p.alignment = WD_ALIGN_PARAGRAPH.CENTER
            set_run(p.add_run(clean(s)), cn=CN_BODY, size=14, bold=True)
            i += 1
            continue

        # 引用
        if s.startswith(">"):
            txt = clean(re.sub(r"^>\s*", "", s))
            p = doc.add_paragraph()
            p.paragraph_format.left_indent = Cm(0.8)
            p.paragraph_format.space_before = Pt(3)
            p.paragraph_format.space_after = Pt(3)
            add_rich(p, txt, size=11, color=RGBColor(0x44, 0x44, 0x44))
            i += 1
            continue

        # 列表
        m = re.match(r"^(\s*)([-*+]|\d+\.)\s+(.*)$", line)
        if m:
            indent, marker, txt = m.group(1), m.group(2), m.group(3)
            style = "List Number" if re.match(r"\d", marker) else "List Bullet"
            p = doc.add_paragraph(style=style)
            p.paragraph_format.left_indent = Cm(0.9 + 0.6 * (len(indent) // 2))
            p.paragraph_format.line_spacing = 1.5
            add_rich(p, txt)
            i += 1
            continue

        # 普通段落
        p = doc.add_paragraph()
        if in_refs:
            p.paragraph_format.line_spacing = 1.25
            add_rich(p, s, size=cfg["ref_size"])
        else:
            p.paragraph_format.first_line_indent = Pt(24)
            add_rich(p, s)
        i += 1

    # 页脚页码
    footer_p = sec.footer.paragraphs[0]
    footer_p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run = footer_p.add_run()
    for kind, txt in [("begin", None), (None, "PAGE"), ("end", None)]:
        if kind:
            fld = OxmlElement("w:fldChar")
            fld.set(qn("w:fldCharType"), kind)
            run._r.append(fld)
        else:
            it = OxmlElement("w:instrText")
            it.set(qn("xml:space"), "preserve")
            it.text = txt
            run._r.append(it)

    doc.save(out_path)
    print(f"  Word 已生成: {out_path}")


def main():
    if len(sys.argv) < 3:
        print(__doc__)
        sys.exit(1)
    md, out = Path(sys.argv[1]), Path(sys.argv[2])
    profile = sys.argv[3] if len(sys.argv) > 3 else "kt"
    if profile not in PROFILES:
        sys.exit(f"profile 只能是 {list(PROFILES)}")
    if not md.exists():
        sys.exit(f"找不到: {md}")
    print(f"生成流程图 …（排版方案: {profile}）")
    figs = build_diagrams()
    print("转换 Word …")
    md_to_docx(md, out, figs, profile=profile)


if __name__ == "__main__":
    main()
