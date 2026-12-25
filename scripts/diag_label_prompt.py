#!/usr/bin/env python3
"""诊断：为什么伪标注会塌陷？—— prompt 变体 × 裁剪方式 对照实验。

现象：用第5章评测的 prompt 做伪标注，8 张明显不同的舌象图得到【逐字相同】的答案
      （"舌质淡红，舌体形态正常，无舌苔"）。而肉眼可见有的图是厚白苔。

假设：
  H1 prompt 问题 —— 评测 prompt 是为「测拒绝能力」设计的（含"不要推测"），
     不适合当生成 prompt；且选项枚举的顺序会让模型选默认项。
  H2 图像问题 —— 原图含人脸/下巴/围巾，舌头占比小；模型没把注意力放在舌头上。

做法：{3 种 prompt} × {原图 / 按 GT mask 裁剪舌体} 跑同一批图，横向对比。
      若 mask 裁剪后答案开始分化 → H2 成立，伪标注应基于裁剪图。
      若换 prompt 后答案开始分化 → H1 成立。

用法：python scripts/diag_label_prompt.py --n 6
"""

import argparse
import re
import sys
from pathlib import Path

import torch
from PIL import Image

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from run_probe import PROMPT, parse                                    # noqa: E402
from run_benchmark import load_model                                   # noqa: E402

BASE = Path("/workspace/test/舌象多模态")
DS = BASE / "data/external/TongeImageDataset-master/extracted/TongeImageDataset"
SRC, MASK = DS / "dataset", DS / "groundtruth/mask"
MODEL = "/workspace/test/model/Qwen3-VL-4B-Instruct"

# ---------------- prompt 变体 ----------------
PROMPTS = {
    # ① 现状：第5章评测 prompt（为"测拒绝"设计）
    "probe": PROMPT,

    # ② 去掉"不要推测"、不给选项枚举的白描式
    "plain": "请描述这张舌象照片中舌头的颜色和舌苔情况，一两句话即可。",

    # ③ 引导式：明确要求对比，并显式警告"不要选默认答案"
    "guided": """你在做中医舌诊。请盯住图中舌头的实际颜色和舌面覆盖物作答。
注意：淡红/薄白苔是最常见的答案，如果你不改动就写它，说明你没在看图。
请先在心里比较"淡白 / 淡红 / 红 / 绛 / 青紫"哪个最接近，再回答：
舌质颜色：<填一个>
舌苔：<无苔 / 薄白 / 厚白 / 黄 / 灰黑>
其他发现：<齿痕 / 裂纹 / 胖大 / 瘀点 / 无>""",
}


def crop_to_tongue(img: Image.Image, mask_p: Path, margin=0.12) -> Image.Image:
    """按 GT mask 的包围盒裁剪，并留一点边距（让模型看到舌缘）。"""
    if not mask_p.is_file():
        return img
    m = Image.open(mask_p).convert("L").resize(img.size)
    bbox = m.getbbox()
    if not bbox:
        return img
    x0, y0, x1, y1 = bbox
    w, h = x1 - x0, y1 - y0
    x0 = max(0, int(x0 - w * margin)); y0 = max(0, int(y0 - h * margin))
    x1 = min(img.width, int(x1 + w * margin)); y1 = min(img.height, int(y1 + h * margin))
    return img.crop((x0, y0, x1, y1))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=6)
    ap.add_argument("--model", default=MODEL)
    args = ap.parse_args()

    files = sorted((p for p in SRC.iterdir() if p.suffix.lower() == ".bmp"),
                   key=lambda p: int(re.search(r"\d+", p.stem).group()))[:args.n]

    proc, model, cls = load_model(args.model)
    print(f"模型: {cls}\n待测: {[f.name for f in files]}\n")

    def ask(image: Image.Image, prompt: str) -> str:
        messages = [{"role": "user",
                     "content": [{"type": "image"}, {"type": "text", "text": prompt}]}]
        text = proc.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        inputs = proc(text=[text], images=[image], return_tensors="pt").to(model.device)
        with torch.no_grad():
            gen = model.generate(**inputs, max_new_tokens=200, do_sample=False)
        gen = gen[:, inputs["input_ids"].shape[1]:]
        return proc.batch_decode(gen, skip_special_tokens=True)[0].strip()

    for f in files:
        base = Image.open(f).convert("RGB")
        cropped = crop_to_tongue(base, MASK / f.name)
        print("=" * 78)
        print(f"### {f.name}   原图 {base.size} → 裁剪后 {cropped.size}")
        for mode, img in (("原图", base), ("裁剪", cropped)):
            for pname, pr in PROMPTS.items():
                raw = ask(img, pr)
                if pname == "probe":
                    v = parse(raw)          # ★ 必须用未展平换行的原始输出解析
                    brief = (f"舌质={v.get('舌质颜色')} 舌形={v.get('舌体形态')} "
                             f"苔色={v.get('舌苔颜色')} 苔质={v.get('舌苔质地')}")
                else:
                    brief = raw.replace("\n", " ")[:90]
                print(f"  [{mode}·{pname:6s}] {brief}")


if __name__ == "__main__":
    main()
