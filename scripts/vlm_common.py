#!/usr/bin/env python3
"""共用的 VLM 推理封装 —— 统一「加载模型 + 问一句」的接口。

为什么要抽出来：
  run_benchmark / compare_annotators / exp_pairwise / 一致性实验 / 鲁棒性实验
  都要做同一件事，各自复制一遍 InternVL 的特殊加载逻辑（把它当包导入 + 打补丁）
  容易出错且难维护。

用法：
    import vlm_common as vc
    ask, cls, free = vc.make_asker(spec)          # spec = models.json 里的一项
    out = ask("a.jpg", PROMPT)                    # 贪心（可复现）
    out = ask("a.jpg", PROMPT, do_sample=True)    # 采样（测自一致性）
    out = ask(pil_image, PROMPT)                  # 也可直接传 PIL.Image（免落盘）
    free()
"""

import json
import sys
from pathlib import Path

import torch
from PIL import Image

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

BASE = Path("/workspace/test/舌象多模态")
MODELS_JSON = BASE / "models.json"

SAMPLE_KW = dict(temperature=0.7, top_p=0.9)


def load_specs(tags=None):
    """读取 models.json，可按 tag 过滤，并剔除路径不存在的。"""
    specs = json.loads(MODELS_JSON.read_text(encoding="utf-8"))
    if tags:
        specs = [s for s in specs if s["tag"] in tags]
    return [s for s in specs if Path(s["path"]).is_dir()]


def _to_image(img) -> Image.Image:
    return img.convert("RGB") if isinstance(img, Image.Image) else Image.open(img).convert("RGB")


def make_asker(spec: dict, max_new_tokens: int = 256):
    """返回 (ask, 类名, free)。ask(img, prompt, do_sample=False) -> str"""
    path, backend = spec["path"], spec.get("backend", "auto")

    if backend == "internvl":
        from run_benchmark import (_build_transform, _dynamic_preprocess,
                                   load_internvl)
        tok, model = load_internvl(path)

        def ask(img, prompt, do_sample=False):
            image = _to_image(img)
            tiles = _dynamic_preprocess(image, image_size=448,
                                        use_thumbnail=True, max_num=12)
            px = torch.stack([_build_transform(448)(t) for t in tiles]).to(torch.bfloat16).cuda()
            kw = dict(max_new_tokens=max_new_tokens, do_sample=do_sample)
            if do_sample:
                kw.update(SAMPLE_KW)
            return model.chat(tok, px, prompt, kw)

        def free():
            nonlocal model, tok
            del model, tok

        return ask, "InternVLChatModel (custom)", free

    from run_benchmark import load_model
    proc, model, cls = load_model(path)

    def ask(img, prompt, do_sample=False):
        """img=None 时走纯文本路径（这三个 Qwen 模型原生支持）。"""
        content = ([{"type": "image"}] if img is not None else []) + \
                  [{"type": "text", "text": prompt}]
        messages = [{"role": "user", "content": content}]
        images = [_to_image(img)] if img is not None else None
        if images is not None:
            try:
                text = proc.apply_chat_template(messages, tokenize=False,
                                                add_generation_prompt=True)
                inputs = proc(text=[text], images=images,
                              return_tensors="pt").to(model.device)
            except Exception:
                inputs = proc(text=[f"<image>\n{prompt}"], images=images,
                              return_tensors="pt").to(model.device)
        else:
            text = proc.apply_chat_template(messages, tokenize=False,
                                            add_generation_prompt=True)
            inputs = proc(text=[text], return_tensors="pt").to(model.device)
        kw = dict(max_new_tokens=max_new_tokens, do_sample=do_sample)
        if do_sample:
            kw.update(SAMPLE_KW)
        with torch.no_grad():
            gen = model.generate(**inputs, **kw)
        gen = gen[:, inputs["input_ids"].shape[1]:]
        return proc.batch_decode(gen, skip_special_tokens=True)[0].strip()

    def free():
        nonlocal model, proc
        del model, proc

    return ask, cls, free


def release():
    """清显存，便于串行跑多个模型。"""
    import gc
    gc.collect()
    torch.cuda.empty_cache()
