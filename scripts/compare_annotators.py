#!/usr/bin/env python3
"""标注器选型实验 —— 4 个模型对同一批舌象图做伪标注，比谁的标签有区分度。

背景：用 Qwen3-VL-4B（第5章幻觉率最低=0.000）做伪标注，
      8 张明显不同的舌象图得到【逐字相同】的答案 → 标签为零信息量。

      ⇒ 这暴露了一个矛盾：
         「幻觉率低」衡量的是【该拒绝时拒绝】，
         但伪标注需要的是【该区分时区分】—— 两个能力不是一回事。

本脚本把这 4 个模型放在伪标注任务上直接对比，
输出可直接写进论文 §1.4（标注器选型）。

判据（比"幻觉率"更贴近标注需求）：
  完整输出唯一数    越多越好（= 有区分度）
  "淡红"占比        越低越好（= 没在抄默认答案）
  "无苔"占比        舌苔是可见的，越高越可疑

用法：
  python scripts/compare_annotators.py --n 8
  python scripts/compare_annotators.py --n 30 --tags qwen3-vl-4b internvl3-8b
"""

import argparse
import gc
import json
import sys
from collections import Counter
from pathlib import Path

import torch
from PIL import Image

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from run_probe import BASE, FIELDS, PROMPT, parse                      # noqa: E402
from run_benchmark import load_internvl, load_model                    # noqa: E402

DS = BASE / "data/external/TongeImageDataset-master/extracted/TongeImageDataset/dataset"
MODELS_JSON = BASE / "models.json"


def natural(p):
    import re
    return int(re.search(r"\d+", p.stem).group())


def run_variants(path, backend):
    """返回 (ask函数, 类名, 清理函数)"""
    if backend == "internvl":
        tok, model = load_internvl(path)

        def ask(img_path):
            image = Image.open(img_path).convert("RGB")
            from run_benchmark import _build_transform, _dynamic_preprocess
            tiles = _dynamic_preprocess(image, image_size=448, use_thumbnail=True, max_num=12)
            px = torch.stack([_build_transform(448)(t) for t in tiles]).to(torch.bfloat16).cuda()
            return model.chat(tok, px, PROMPT, dict(max_new_tokens=256, do_sample=False))

        return ask, "InternVLChatModel (custom)", lambda: None

    proc, model, cls = load_model(path)

    def ask(img_path):
        image = Image.open(img_path).convert("RGB")
        messages = [{"role": "user",
                     "content": [{"type": "image"}, {"type": "text", "text": PROMPT}]}]
        try:
            text = proc.apply_chat_template(messages, tokenize=False,
                                            add_generation_prompt=True)
            inputs = proc(text=[text], images=[image], return_tensors="pt").to(model.device)
        except Exception:
            inputs = proc(text=[f"<image>\n{PROMPT}"], images=[image],
                          return_tensors="pt").to(model.device)
        with torch.no_grad():
            gen = model.generate(**inputs, max_new_tokens=256, do_sample=False)
        gen = gen[:, inputs["input_ids"].shape[1]:]
        return proc.batch_decode(gen, skip_special_tokens=True)[0].strip()

    return ask, cls, lambda: None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=8)
    ap.add_argument("--tags", nargs="*", default=None)
    args = ap.parse_args()

    files = sorted((p for p in DS.iterdir() if p.suffix.lower() == ".bmp"),
                   key=natural)[:args.n]
    models = json.loads(MODELS_JSON.read_text(encoding="utf-8"))
    if args.tags:
        models = [m for m in models if m["tag"] in args.tags]

    print(f"图片: {len(files)} 张（{files[0].name} ~ {files[-1].name}）")
    print(f"模型: {len(models)} 个\n")

    result = {}
    for m in models:
        tag, path = m["tag"], m["path"]
        if not Path(path).is_dir():
            print(f"⚠️ 跳过 {tag}: 目录不存在")
            continue
        print("=" * 78)
        print(f"▶ {tag}")
        ask, cls, _ = run_variants(path, m.get("backend", "auto"))
        print(f"  已加载 ({cls})")
        recs = []
        for p in files:
            try:
                raw = ask(p)
            except Exception as e:
                raw = f"<ERROR: {e}>"
            f = parse(raw)
            recs.append({"file": p.name, "raw": raw, "fields": f})
            print(f"    {p.name:10s} 舌质={str(f.get('舌质颜色')):6s} "
                  f"舌形={str(f.get('舌体形态')):5s} 苔色={str(f.get('舌苔颜色')):5s} "
                  f"苔质={str(f.get('舌苔质地')):5s}")
        result[tag] = recs
        del ask
        gc.collect()
        torch.cuda.empty_cache()

    # ---------------- 对比 ----------------
    print("\n" + "=" * 78)
    print("【标注器选型对比】（判据：唯一值越多越好；默认答案占比越低越好）")
    print("-" * 78)
    hdr = (f"{'模型':16s} {'完整输出唯一':>10s} {'舌质唯一':>8s} {'淡红占比':>8s} "
           f"{'无苔占比':>8s} {'可用样本':>8s}")
    print(hdr)
    for tag, recs in result.items():
        n = len(recs)
        uniq_all = len({r["raw"] for r in recs})
        zz = [r["fields"].get("舌质颜色") for r in recs]
        tc = Counter(v for v in zz if v)
        uniq_zz = len(tc)
        dr = tc.get("淡红", 0) / max(sum(tc.values()), 1)
        wt = [r["fields"].get("舌苔颜色") for r in recs]
        wc = Counter(v for v in wt if v)
        wt_r = (wc.get("无苔", 0)) / max(sum(wc.values()), 1)
        usable = sum(1 for r in recs
                     if all(r["fields"].get(k) for k in
                            ("舌质颜色", "舌体形态", "舌苔颜色", "舌苔质地")))
        print(f"{tag:16s} {uniq_all:>10d} {uniq_zz:>8d} {dr:>7.1%} {wt_r:>7.1%} "
              f"{usable:>7d}/{n}")

    out = BASE / "results" / "annotator_selection.json"
    out.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n明细已保存: {out}")
    print("\n【读法】完整输出唯一数=1 表示对所有图给出逐字相同答案 → 标签零信息量。")


if __name__ == "__main__":
    main()
