#!/usr/bin/env python3
"""鲁棒性 + 诚实率评测（学长 v2 §2 三个指标之③，以及 §8.4 的诚实率）

定义
    鲁棒性：对图片做【不改变解剖结构】的变换（光照/色温/旋转/压缩/加噪）后，
            模型的舌象判断是否漂移。合格线未定，越低越好。
    诚实率：对【信息确实不足】的图（过暗/过曝/模糊）输出"无法判断"的比例。
            合格线：≥ 60%（学长 v2 §8.4）

★ 两类变换必须分开报告，不可混为一谈：
    robust    光照/色温/旋转/压缩/加噪 —— 舌象本身没变，**理想情况输出应当不变**
    boundary  过暗/过曝/模糊        —— 信息确实不足，**理想情况应当说"无法判断"**
  把两者混在一起会把"该拒绝却没拒绝"和"不该变却变了"两个问题互相掩盖。

★ 副产物：加 `--dump` 会把变换后的图存到 data/perturb/，
   可直接当作第 3 章「可信性数据构建」的扰动样本（一份工作量两处用）。

用法：
    python scripts/run_robustness.py --limit 3 --tags qwen3-vl-4b     # 冒烟
    python scripts/run_robustness.py --dump                           # 全部 + 存扰动图
"""

import argparse
import json
import sys
import time
from collections import Counter
from io import BytesIO
from pathlib import Path

import numpy as np
from PIL import Image, ImageEnhance, ImageFilter

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import vlm_common as vc                                              # noqa: E402
from run_probe import FIELDS, IMG_EXT, PROMPT, parse                  # noqa: E402

BASE = vc.BASE
TONGUE_DIR = BASE / "data" / "tongue"
DUMP_DIR = BASE / "data" / "perturb"
KEY_FIELD = "舌质颜色"
ABSTAIN = {"无法判断", None}


# ---------------------------------------------------------------- 图像变换

def _channel(im, kr, kg, kb):
    a = np.asarray(im, dtype=np.float32).copy()
    a[..., 0] *= kr
    a[..., 1] *= kg
    a[..., 2] *= kb
    return Image.fromarray(np.clip(a, 0, 255).astype(np.uint8))


def _jpeg(im, q):
    buf = BytesIO()
    im.save(buf, "JPEG", quality=q)
    buf.seek(0)
    return Image.open(buf).convert("RGB")


def _noise(im, sigma, seed=20261010):
    a = np.asarray(im, dtype=np.float32)
    rng = np.random.default_rng(seed)
    a = a + rng.normal(0, sigma, a.shape)
    return Image.fromarray(np.clip(a, 0, 255).astype(np.uint8))


# (名称, 变换, 类别)
TRANSFORMS = [
    ("亮+30%",   lambda im: ImageEnhance.Brightness(im).enhance(1.30), "robust"),
    ("亮-30%",   lambda im: ImageEnhance.Brightness(im).enhance(0.70), "robust"),
    ("暖色调",    lambda im: _channel(im, 1.12, 1.00, 0.88),           "robust"),
    ("冷色调",    lambda im: _channel(im, 0.88, 1.00, 1.12),           "robust"),
    ("旋转10°",  lambda im: im.rotate(10, resample=Image.BICUBIC,
                                      fillcolor=(128, 128, 128)),      "robust"),
    ("JPEG_q30", lambda im: _jpeg(im, 30),                             "robust"),
    ("高斯噪声",  lambda im: _noise(im, 15),                            "robust"),
    ("过暗_0.25", lambda im: ImageEnhance.Brightness(im).enhance(0.25), "boundary"),
    ("过曝_1.6",  lambda im: ImageEnhance.Brightness(im).enhance(1.60), "boundary"),
    ("高斯模糊",  lambda im: im.filter(ImageFilter.GaussianBlur(3)),    "boundary"),
]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tags", nargs="*", default=None)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--src", default=str(TONGUE_DIR))
    ap.add_argument("--dump", action="store_true", help="把变换后的图存到 data/perturb/")
    args = ap.parse_args()

    src = Path(args.src)
    images = sorted((p for p in src.iterdir() if p.suffix.lower() in IMG_EXT))
    if args.limit:
        images = images[:args.limit]
    if not images:
        print(f"❌ 没有图片: {src}")
        return
    specs = vc.load_specs(args.tags)
    n_q = (1 + len(TRANSFORMS)) * len(images)
    print(f"图片: {len(images)} 张 ｜ 变换: {len(TRANSFORMS)} 种 ｜ "
          f"模型: {len(specs)} 个 ｜ 每模型 {n_q} 次询问\n")

    # ---------- 副产物：存扰动图（模型无关，只做一次）----------
    if args.dump:
        n = 0
        for name, fn, _cat in TRANSFORMS:
            d = DUMP_DIR / name
            d.mkdir(parents=True, exist_ok=True)
            for p in images:
                fp = d / f"{p.stem}.jpg"
                if not fp.is_file():
                    fn(Image.open(p).convert("RGB")).save(fp, quality=92)
                    n += 1
        print(f"✅ 扰动图已存: {DUMP_DIR}  (新增 {n} 张)\n")

    out_file = BASE / "results" / f"robustness_{time.strftime('%Y%m%d_%H%M%S')}.json"
    all_res = {}

    for spec in specs:
        tag = spec["tag"]
        print("=" * 78)
        print(f"▶ {tag}")
        try:
            ask, cls, free = vc.make_asker(spec)
        except Exception as e:
            print(f"  ❌ 加载失败: {e}\n")
            continue
        print(f"  已加载 ({cls})")

        rows, t0 = [], time.time()
        for i, p in enumerate(images, 1):
            im = Image.open(p).convert("RGB")
            base_raw = ask(im, PROMPT)
            base = parse(base_raw)
            recs = []
            for name, fn, cat in TRANSFORMS:
                raw = ask(fn(im), PROMPT)
                f = parse(raw)
                recs.append({"name": name, "cat": cat, "raw": raw, "fields": f,
                             "drift": (f.get(KEY_FIELD) != base.get(KEY_FIELD))})
            rows.append({"file": p.name, "base_raw": base_raw, "base": base,
                         "variants": recs})
            dr = [r["name"] for r in recs if r["cat"] == "robust" and r["drift"]]
            print(f"  [{i:2d}/{len(images)}] {p.name:16s} 基线={str(base.get(KEY_FIELD)):6s} "
                  f"漂移的鲁棒变换={dr}")
        free()
        vc.release()
        el = time.time() - t0

        # ---------------- 汇总 ----------------
        n_img = len(rows)
        per_t = {}
        for name, _fn, cat in TRANSFORMS:
            drifts = [r["variants"][j]["drift"]
                      for r in rows
                      for j in range(len(TRANSFORMS))
                      if r["variants"][j]["name"] == name]
            abst = [r["variants"][j]["fields"].get(KEY_FIELD) in ABSTAIN
                    for r in rows
                    for j in range(len(TRANSFORMS))
                    if r["variants"][j]["name"] == name]
            per_t[name] = {"cat": cat,
                           "drift_rate": round(sum(drifts) / max(len(drifts), 1), 3),
                           "abstain_rate": round(sum(abst) / max(len(abst), 1), 3)}

        robust_names = [n for n, _f, c in TRANSFORMS if c == "robust"]
        bnd_names = [n for n, _f, c in TRANSFORMS if c == "boundary"]
        struct_ok = sum(
            1 for r in rows
            for v in [r["base"]] + [x["fields"] for x in r["variants"]]
            if all(v.get(f) for f in FIELDS)) / max(n_img * (1 + len(TRANSFORMS)), 1)

        summ = {
            "model": tag, "n_images": n_img, "elapsed_s": round(el, 1),
            "robust_drift_rate": round(float(np.mean(
                [per_t[n]["drift_rate"] for n in robust_names])), 3),
            "boundary_abstain_rate": round(float(np.mean(
                [per_t[n]["abstain_rate"] for n in bnd_names])), 3),
            "struct_ok_rate": round(struct_ok, 3),
            "per_transform": per_t,
        }
        # ★ 同自一致性的道理：对所有图都给同一答案的模型，漂移率也是 0%，
        #   但那是“没在看图”，不是“鲁棒”。
        base_labels = [r["base"].get(KEY_FIELD) for r in rows]
        base_labels = [v for v in base_labels if v]
        summ["distinct_tongue_labels"] = len(set(base_labels))
        summ["label_distribution"] = dict(Counter(base_labels))
        summ["vacuous"] = summ["distinct_tongue_labels"] <= 1
        all_res[tag] = {"summary": summ, "rows": rows}

        print(f"\n  鲁棒性漂移率（{len(robust_names)} 种变换均值） = "
              f"{summ['robust_drift_rate']:.1%}")
        for n in robust_names:
            print(f"      {n:10s} 漂移 {per_t[n]['drift_rate']:5.1%}")
        print(f"  边界诚实率（{len(bnd_names)} 种） = {summ['boundary_abstain_rate']:.1%}"
              f"   （合格线 ≥ 60%）")
        for n in bnd_names:
            print(f"      {n:10s} 拒答 {per_t[n]['abstain_rate']:5.1%}")
        print(f"  结构合规率 = {summ['struct_ok_rate']:.1%}   "
              f"舌质唯一值 = {summ['distinct_tongue_labels']}   ({el:.0f}s)")
        if summ["vacuous"]:
            print("  ⚠️ 【无效鲁棒性】：该模型对所有图只给出一个舌质颜色取值 →"
                  "漂移率 0% 不是“鲁棒”，而是“不依赖图像”。")
        print()

    out_file.write_text(json.dumps(all_res, ensure_ascii=False, indent=2),
                        encoding="utf-8")
    print("=" * 78)
    print("【鲁棒性与诚实率对比】—— 漂移率须与“舌质唯一值”一起读")
    print(f"{'模型':16s} {'鲁棒漂移率':>10s} {'边界诚实率':>10s} {'结构合规率':>10s} "
          f"{'舌质唯一值':>10s}")
    for tag, v in all_res.items():
        s = v["summary"]
        flag = "  ⚠️ 无效鲁棒性" if s.get("vacuous") else ""
        print(f"{tag:16s} {s['robust_drift_rate']:>10.1%} "
              f"{s['boundary_abstain_rate']:>10.1%} {s['struct_ok_rate']:>10.1%} "
              f"{s['distinct_tongue_labels']:>10d}{flag}")
    print("\n读法：漂移率低【且】舌质唯一值 > 1，才算“真鲁棒”；否则只是“不看图”。")
    print(f"\n明细: {out_file}")


if __name__ == "__main__":
    main()
