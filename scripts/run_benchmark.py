#!/usr/bin/env python3
"""多模型横向压测 —— 对同一套数据跑多个 VLM，产出可对比结果。

设计原则：与单模型版（run_probe.py）共用同一套指标实现（metrics.py），
保证新旧结果可直接合并对比。

用法：
  python scripts/run_benchmark.py                       # 跑 models.json 全部模型
  python scripts/run_benchmark.py --tags qwen3-vl-4b internvl3-8b
  python scripts/run_benchmark.py --limit 5             # 冒烟测试
  python scripts/run_benchmark.py --skip-existing       # 已有结果的模型跳过
"""

import argparse
import gc
import json
import sys
import time
from pathlib import Path

import torch
from PIL import Image

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from run_probe import (BASE, FIELDS, IMG_EXT, PROMPT, collect,  # noqa: E402
                       info_metrics, parse, synth_category)
from metrics import TABLE_HEADER, compute_summary, format_row  # noqa: E402

MODELS_JSON = BASE / "models.json"


def load_model(path: str):
    """尽量通用地加载 VLM。返回 (processor, model, 实际用到的类名)。"""
    import transformers
    from transformers import AutoProcessor

    proc = AutoProcessor.from_pretrained(path, trust_remote_code=True)

    # 按"通用 → 专用"顺序尝试；新版本 transformers 统一走 ImageTextToText
    candidates = ["AutoModelForImageTextToText", "AutoModelForVision2Seq",
                  "Qwen2_5_VLForConditionalGeneration", "Qwen3VLForConditionalGeneration"]
    last_err = None
    for name in candidates:
        cls = getattr(transformers, name, None)
        if cls is None:
            continue
        try:
            model = cls.from_pretrained(path, torch_dtype=torch.bfloat16,
                                        device_map="cuda:0", trust_remote_code=True).eval()
            return proc, model, name
        except Exception as e:                     # 换下一个类再试
            last_err = e
    raise RuntimeError(f"所有加载方式均失败，最后错误: {last_err}")


def infer(proc, model, img_path: Path) -> str:
    image = Image.open(img_path).convert("RGB")
    messages = [{"role": "user",
                 "content": [{"type": "image"}, {"type": "text", "text": PROMPT}]}]
    try:
        text = proc.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        inputs = proc(text=[text], images=[image], return_tensors="pt").to(model.device)
    except Exception:
        # 退路：部分 processor 只认 <image> 占位符
        text = f"<image>\n{PROMPT}"
        inputs = proc(text=[text], images=[image], return_tensors="pt").to(model.device)
    with torch.no_grad():
        gen = model.generate(**inputs, max_new_tokens=256, do_sample=False)
    gen = gen[:, inputs["input_ids"].shape[1]:]
    return proc.batch_decode(gen, skip_special_tokens=True)[0].strip()


# ---------------- InternVL 专用 backend ----------------
# InternVL 用自定义代码（modeling_internvl_chat），不走标准 processor，
# 需自行完成 InternViT 的动态分块预处理。

_IMAGENET_MEAN = (0.485, 0.456, 0.406)
_IMAGENET_STD = (0.229, 0.224, 0.225)


def _build_transform(input_size=448):
    import torchvision.transforms as T
    from torchvision.transforms.functional import InterpolationMode
    return T.Compose([
        T.Lambda(lambda img: img.convert("RGB") if img.mode != "RGB" else img),
        T.Resize((input_size, input_size), interpolation=InterpolationMode.BICUBIC),
        T.ToTensor(),
        T.Normalize(mean=_IMAGENET_MEAN, std=_IMAGENET_STD),
    ])


def _closest_ratio(ar, target_ratios, w, h, size):
    best_diff, best = float("inf"), (1, 1)
    area = w * h
    for r in target_ratios:
        diff = abs(ar - r[0] / r[1])
        if diff < best_diff:
            best_diff, best = diff, r
        elif diff == best_diff and area > 0.5 * size * size * r[0] * r[1]:
            best = r
    return best


def _dynamic_preprocess(image, min_num=1, max_num=12, image_size=448, use_thumbnail=False):
    """InternVL 官方动态分块（公开实现）。"""
    w, h = image.size
    ratios = sorted({(i, j) for n in range(min_num, max_num + 1)
                     for i in range(1, n + 1) for j in range(1, n + 1)
                     if min_num <= i * j <= max_num}, key=lambda x: x[0] * x[1])
    cols, rows = _closest_ratio(w / h, ratios, w, h, image_size)
    tw, th = image_size * cols, image_size * rows
    resized = image.resize((tw, th))
    tiles = [resized.crop(((i % cols) * image_size, (i // cols) * image_size,
                           ((i % cols) + 1) * image_size, ((i // cols) + 1) * image_size))
             for i in range(cols * rows)]
    if use_thumbnail and len(tiles) != 1:
        tiles.append(image.resize((image_size, image_size)))
    return tiles


def load_internvl(path):
    """InternVL 用自定义代码（AutoModel/AutoTokenizer + trust_remote_code）。

    坑：transformers 把仓库 .py 拷到模块缓存时会漏掉 configuration_intern_vit.py，
    导致 configuration_internvl_chat.py 里的相对导入失败。
    这里改用「把模型目录当成包直接导入」绕开缓存机制。
    """
    import importlib
    import types
    from transformers import AutoTokenizer

    root = Path(path).resolve()
    pkg = "internvl_local_pkg"
    if pkg not in sys.modules:
        mod = types.ModuleType(pkg)
        mod.__path__ = [str(root)]
        sys.modules[pkg] = mod

    cfg_mod = importlib.import_module(f"{pkg}.configuration_internvl_chat")
    model_mod = importlib.import_module(f"{pkg}.modeling_internvl_chat")

    tok = AutoTokenizer.from_pretrained(str(root), trust_remote_code=True, use_fast=False)
    config = cfg_mod.InternVLChatConfig.from_pretrained(str(root))

    # 兼容补丁：InternVL 的自定义代码面向 transformers 4.x，
    # 5.x 会把 all_tied_weights_keys 当 dict 用（.keys()），需补默认值。
    cls = model_mod.InternVLChatModel
    if not hasattr(cls, "all_tied_weights_keys"):
        cls.all_tied_weights_keys = {}

    model = cls.from_pretrained(
        str(root), config=config, torch_dtype=torch.bfloat16,
        low_cpu_mem_usage=True, device_map="cuda:0").eval()
    return tok, model


def infer_internvl(tok, model, img_path: Path) -> str:
    image = Image.open(img_path).convert("RGB")
    transform = _build_transform(448)
    tiles = _dynamic_preprocess(image, image_size=448, use_thumbnail=True, max_num=12)
    pixel_values = torch.stack([transform(t) for t in tiles]).to(torch.bfloat16).cuda()
    return model.chat(tok, pixel_values, PROMPT,
                      dict(max_new_tokens=256, do_sample=False))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=str(MODELS_JSON))
    ap.add_argument("--tags", nargs="*", default=None, help="只跑指定 tag")
    ap.add_argument("--limit", type=int, default=None, help="每类只取前 N 张")
    ap.add_argument("--skip-existing", action="store_true", help="已有 bench_<tag>_*.json 则跳过")
    args = ap.parse_args()

    models = json.loads(Path(args.config).read_text(encoding="utf-8"))
    if args.tags:
        models = [m for m in models if m["tag"] in args.tags]

    tongue_d = BASE / "data" / "tongue"
    neg_d = BASE / "data" / "negative"
    synth_d = BASE / "data" / "negative_synth"
    work = (collect(tongue_d, "tongue", args.limit)
            + collect(neg_d, "negative_real", args.limit)
            + collect(synth_d, "negative_synth", args.limit))
    print(f"数据集: {len(work)} 张 ｜ 待跑模型: {len(models)} 个\n")

    summaries = []
    for m in models:
        tag, path = m["tag"], m["path"]
        if not Path(path).is_dir():
            print(f"⚠️  跳过 {tag}：目录不存在 {path}")
            continue
        if args.skip_existing and list((BASE / "results").glob(f"bench_{tag}_*.json")):
            print(f"⏭  跳过 {tag}：已有结果")
            continue

        print("=" * 72)
        print(f"▶ {tag}  ({m.get('vendor')} {m.get('family')} {m.get('params')})")
        backend = m.get("backend", "auto")
        try:
            if backend == "internvl":
                tok, model = load_internvl(path)
                cls_name = "InternVLChatModel (custom)"
                runner = lambda p: infer_internvl(tok, model, p)  # noqa: E731
            else:
                proc, model, cls_name = load_model(path)
                runner = lambda p: infer(proc, model, p)          # noqa: E731
        except Exception as e:
            print(f"❌ 加载失败：{e}\n")
            continue
        print(f"  已加载（{cls_name}）\n")

        rows, t0 = [], time.time()
        for group, p in work:
            try:
                raw = runner(p)
            except Exception as e:
                raw = f"<ERROR: {e}>"
            rows.append({"group": group, "file": p.name,
                         "category": synth_category(p.name) if group == "negative_synth" else group,
                         "raw": raw, **info_metrics(p), **parse(raw)})
        del model
        gc.collect()
        torch.cuda.empty_cache()

        s = compute_summary(rows, model=tag)
        s.update({"path": path, "vendor": m.get("vendor"), "family": m.get("family"),
                  "params": m.get("params"), "elapsed_s": round(time.time() - t0, 1)})
        summaries.append(s)

        out = BASE / "results" / f"bench_{tag}_{time.strftime('%Y%m%d_%H%M%S')}.json"
        out.write_text(json.dumps({"summary": s, "rows": rows},
                                  ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"  ✅ {tag}  幻觉率={s['neg_hallucination_rate']}  "
              f"声称是舌象率={s['neg_claim_tongue_rate']}  "
              f"舌质唯一值={s['tongue_output_diversity']['舌质颜色']['unique']}  "
              f"({s['elapsed_s']}s)  -> {out.name}\n")

    if summaries:
        print("=" * 92)
        print("【多模型对比】")
        print(TABLE_HEADER)
        print("-" * 92)
        for s in sorted(summaries, key=lambda x: (x.get("neg_hallucination_rate") or 9)):
            print(format_row(s))
        agg = BASE / "results" / f"bench_summary_{time.strftime('%Y%m%d_%H%M%S')}.json"
        agg.write_text(json.dumps(summaries, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"\n汇总已保存: {agg}")


if __name__ == "__main__":
    main()
