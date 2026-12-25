#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
把 sft_negctl/train.jsonl（OpenAI 内容块格式）转成 LLaMA-Factory 的
sharegpt 多模态格式：

    旧: {"messages":[{"role":"user","content":[{"type":"image_url","value":P},
                                             {"type":"text","value":T}]}, ...]}
    新: {"messages":[{"role":"user","content":"<image>T"}, ...], "images":[P]}
"""
import json
from pathlib import Path

SRC = Path("/workspace/test/舌象多模态/data/sft_negctl/train.jsonl")
DST = Path("/workspace/test/舌象多模态/data/sft_negctl/train_lf.jsonl")


def flatten(content) -> str:
    """把内容块列表压成字符串"""
    if isinstance(content, str):
        return content
    parts = []
    for blk in content:
        if blk.get("type") == "text":
            parts.append(blk["value"])
    return "\n".join(parts)


def main():
    rows = [json.loads(l) for l in SRC.read_text(encoding="utf-8").splitlines() if l.strip()]
    out, n_pos, n_neg = [], 0, 0

    for r in rows:
        msgs, images = [], []
        for m in r["messages"]:
            c = m["content"]
            if m["role"] == "user":
                text, img = "", None
                if isinstance(c, list):
                    for blk in c:
                        if blk.get("type") == "text":
                            text = blk["value"]
                        elif blk.get("type") == "image_url":
                            img = blk["value"]
                else:
                    text = c
                if img:
                    images.append(img)
                    text = "<image>" + text
                msgs.append({"role": "user", "content": text})
            else:
                msgs.append({"role": m["role"], "content": flatten(c)})

        # 粗略判定正负：回复里出现"是"且不含"无法判断/不是"算正样本
        ans = msgs[-1]["content"]
        if "无法判断" in ans or "不是舌象" in ans or "非舌象" in ans:
            n_neg += 1
        else:
            n_pos += 1

        out.append({"messages": msgs, "images": images})

    DST.write_text("\n".join(json.dumps(o, ensure_ascii=False) for o in out),
                   encoding="utf-8")
    print(f"转换完成: {len(out)} 条 → {DST}")
    print(f"  含拒识语义(负): {n_neg}   正常描述(正): {n_pos}")
    print(f"  单条示例 keys: {list(out[0].keys())}")
    print(f"  user content 前 60 字: {out[0]['messages'][0]['content'][:60]!r}")
    print(f"  images: {out[0]['images']}")


if __name__ == "__main__":
    main()
