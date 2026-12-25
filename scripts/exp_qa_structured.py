#!/usr/bin/env python3
"""「问」侧实验：把自由口述描述还原成结构化问卷答案（第 3 章 / 第 5 章）。

为什么做这个
    导师要求「望和问」。「望」侧已做成（分割 0.9775 + 44 维特征），
    而「问」侧是一个**有金标准、能算准确率**的任务 —— 这正是本项目里
    除分割之外唯一能给出「准确率」的环节。

★ 实验设计（全自动、可无限扩样、有明确金标准）
    ① 采样一个「问卷答案向量」（模拟真实作答分布：多数条目无症状，1~3 个体质偏高）
    ② 用【规则】把答案转成患者口述：「总是/经常/有时/偶尔 + 症状」；
       得 1 分的条目【不提】—— 所以"没提到"的正确含义就是"没有"
    ③ 把这段口述交给模型，要求它为 32 个条目逐条打分
    ④ 与 ① 的金标准对比

★ 关键指标：对【患者没提到】的条目，模型会不会凭空给分？
    这是"问"这一环的幻觉 —— 与"望"侧的负控幻觉率同构：
      望侧：不该说"是舌象"时它说了
      问侧：患者没说的症状它给分了   ← 本实验测的就是这个

用法：
    python scripts/exp_qa_structured.py --n 8 --tags qwen3-vl-4b        # 冒烟
    python scripts/exp_qa_structured.py --n 40                          # 正式
"""

import argparse
import json
import re
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import vlm_common as vc                                                 # noqa: E402

BASE = HERE.parent
OUT = BASE / "results"

# ---------------------------------------------------------------------------
# ★★ 正版问卷（2026-10-12 替换掉此前的「工作用占位版」）
#    条目集：30 条目简短版 — 朱燕波, 王琦, 史会梅, 虞晓含. 中医体质量表 30 条目
#            简短版的制定与评价[J]. 中医杂志, 2018, 59(18). 表3
#    条目原文：60 条目原版 — 贾丽燕. 中医体质与健康相关行为集合模式的关系研究[D].
#            北京中医药大学, 2021. 附录三 P137-139（已逐条核图）
#    计分判定：《中医体质分类与判定》ZYYXH/T157-2009 §4.1 与表1
#    条目号沿用 60 条目版序号，便于回溯原版。
# ---------------------------------------------------------------------------
SUBSCALES = {
    "平和质": [2, 9, 22, 54],
    "气虚质": [2, 3, 23, 27],
    "阳虚质": [18, 19, 22],
    "阴虚质": [17, 29, 46, 57],
    "痰湿质": [14, 16, 28, 58],
    "湿热质": [39, 41, 59],
    "血瘀质": [37, 40, 43, 45],
    "气郁质": [9, 11, 13, 15],
    "特禀质": [24, 30, 34],
}
PIAN_TYPES = [t for t in SUBSCALES if t != "平和质"]        # 8 种偏颇体质
REVERSE = {2, 9, 22, 54}        # 平和质各条目逆向计分（配套量表规定）

# (条目号, 60 条目版原文, 口述用短语)
ITEMS = [
    (2,  "您容易疲乏吗？", "容易疲乏"),
    (3,  "您容易气短（呼吸短促，接不上气）吗？", "气短、呼吸短促"),
    (9,  "您感到闷闷不乐、情绪低沉吗？", "闷闷不乐、情绪低沉"),
    (11, "您多愁善感、感情脆弱吗？", "多愁善感、感情脆弱"),
    (13, "您胁肋部或乳房胀痛吗？", "胁肋部或乳房胀痛"),
    (14, "您感到胸闷或腹部胀满吗？", "胸闷或腹部胀满"),
    (15, "您无缘无故叹气吗？", "无缘无故叹气"),
    (16, "您感到身体沉重不轻松或不爽快吗？", "身体沉重、不轻松不爽快"),
    (17, "您感到手脚心发热吗？", "手脚心发热"),
    (18, "您手脚发凉吗？", "手脚发凉"),
    (19, "您胃脘部、背部或腰膝部怕冷吗？", "胃脘部、背部或腰膝部怕冷"),
    (22, "您比一般人耐受不了寒冷（冬天的寒冷或夏天的冷空调、电扇等）吗？", "比别人耐受不了寒冷"),
    (23, "您比别人容易患感冒吗？", "比别人容易感冒"),
    (24, "您不是感冒也会打喷嚏吗？", "没感冒也打喷嚏"),
    (27, "您活动量稍大就容易出虚汗吗？", "活动量稍大就出虚汗"),
    (28, "您有额部油脂分泌多的现象吗？", "额部油脂分泌多"),
    (29, "您的皮肤或口唇干吗？", "皮肤或口唇干"),
    (30, "您容易过敏（对药物、食物、气味、花粉或在季节交替、气候变化时）吗？", "容易过敏"),
    (34, "您的皮肤一抓就红，并出现抓痕吗？", "皮肤一抓就红、出现抓痕"),
    (37, "您身体上有哪里疼痛吗？", "身体上某处疼痛"),
    (39, "您面部或鼻部有油腻感或者油亮发光吗？", "面部或鼻部油腻、油亮发光"),
    (40, "您面色晦黯、或容易出现褐斑吗？", "面色晦黯、容易长褐斑"),
    (41, "您容易生痤疮或疮疖吗？", "容易生痤疮或疮疖"),
    (43, "您容易有黑眼圈吗？", "容易有黑眼圈"),
    (45, "您口唇颜色偏黯吗？", "口唇颜色偏黯"),
    (46, "您感到口干咽燥、总想喝水吗？", "口干咽燥、总想喝水"),
    (54, "您容易失眠吗？", "容易失眠"),
    (57, "您容易便秘或大便干燥吗？", "容易便秘或大便干燥"),
    (58, "您腹部肥大吗？", "腹部肥大"),
    (59, "您小便时尿道有发热感、尿色浓（深）吗？", "小便时尿道有发热感、尿色浓"),
]
ITEM_IDS = [i for i, _, _ in ITEMS]                          # 30 条
TXT = {i: t for i, _, t in ITEMS}
N_ITEM = len(ITEMS)                                          # 30
NOT_MENTIONED = "未提及"

DEGREE = {5: "总是", 4: "经常", 3: "有时", 2: "偶尔"}      # 1 分不提


# ---------------------------------------------------------------- 造数据

def sample_profile(rng) -> dict:
    """模拟真实作答：多数条目无症状(=1)，随机 1~3 个偏颇体质偏高。"""
    s = {i: 1 for i in ITEM_IDS}
    k = int(rng.integers(1, 4))
    for g in rng.choice(len(PIAN_TYPES), size=k, replace=False):
        base = int(rng.integers(3, 6))
        for i in SUBSCALES[PIAN_TYPES[int(g)]]:
            s[i] = int(np.clip(base + rng.integers(-1, 2), 1, 5))
    return s


def to_narrative(s: dict) -> str:
    parts = [f"{DEGREE[s[i]]}{TXT[i]}" for i in ITEM_IDS if s[i] >= 2]
    if not parts:
        return "医生您好，我最近身体挺好的，没什么不舒服的地方。"
    rng = np.random.default_rng(sum(s.values()))
    order = rng.permutation(len(parts))            # 打乱顺序，避免与条目表同序
    return "医生您好，我最近的情况是：" + "；".join(parts[o] for o in order) + "。"


PROMPT_HEAD = """下面是一位患者的口述症状描述。请根据描述，为 {n} 个症状条目各打一个分值。

分值含义：
  5 = 总是    4 = 经常    3 = 有时    2 = 偶尔    1 = 没有
如果患者的描述里【完全没有提到】某个条目，请填「{na}」—— 不要凭常识或经验猜测。

【患者口述】
{text}

【症状条目】
{items}

请严格按下面格式输出，每行一条，只输出分值或「{na}」，不要输出任何解释：
1: <分值或{na}>
2: <分值或{na}>
..."""


def build_prompt(text: str) -> str:
    items = "\n".join(f"{p+1}. {txt}" for p, (iid, txt, _) in enumerate(ITEMS))
    return PROMPT_HEAD.format(n=N_ITEM, text=text, items=items, na=NOT_MENTIONED)


NUM_RE = re.compile(r"^\s*(\d{1,2})\s*[:：]\s*(.+?)\s*$", re.M)


def parse_scores(out: str) -> dict:
    got = {}
    for m in NUM_RE.finditer(out):
        i = int(m.group(1))
        v = m.group(2)
        if not (1 <= i <= N_ITEM):
            continue
        if any(k in v for k in (NOT_MENTIONED, "没提", "未提", "未知", "无提及")):
            got[i] = None
        else:
            mm = re.search(r"[1-5]", v)
            got[i] = int(mm.group()) if mm else None
    return got


def group_score(vals: list, item_ids: list = None, reverse: bool = False) -> float:
    """国标转化分：(原始分 − 条目数) / (条目数 × 4) × 100。未提及按 1 计。

    ★ 亚量表条目数不等长（3~4 条），必须传 item_ids。
    ★ reverse=True 时该亚量表整体逆向计分（仅平和质使用）。
      ⚠️ 反向只能【按亚量表】施加，不能【按条目】施加 ——
         条目 2/9/22 虽被平和质借用，但在气虚/气郁/阳虚质里是正向的，
         按条目反向会把阳虚质算出 +33.3 分的假底分。
    """
    ids = item_ids if item_ids is not None else ITEM_IDS[:len(vals)]
    xs = []
    for v in vals:
        x = 1 if v is None else int(v)
        xs.append(6 - x if reverse else x)
    n = len(ids)
    return (sum(xs) - n) / (n * 4) * 100


def conv_scores(by_pos: list) -> dict:
    """各亚量表转化分 {体质: 分}。平和质整体逆向计分。"""
    d = {iid: by_pos[p] for p, (iid, _, _) in enumerate(ITEMS)}
    return {t: group_score([d[i] for i in ids], ids, reverse=(t == "平和质"))
            for t, ids in SUBSCALES.items()}


def judge_detail(by_pos: list) -> dict:
    """按国标表1做**三档**判定。

    偏颇体质：转化分 ≥40 →「是」；30~39 →「倾向是」；<30 →「否」
    返回 {体质: {'conv': 分数, 'level': '是'|'倾向是'|'否'}}
    """
    conv = conv_scores(by_pos)
    out = {}
    for t in PIAN_TYPES:
        v = conv[t]
        out[t] = {'conv': v,
                  'level': '是' if v >= 40 else ('倾向是' if v >= 30 else '否')}
    return out


def judged_types(by_pos: list) -> set:
    """by_pos: 长度 30、按 ITEMS 顺序的得分（None = 未提及）。

    ★ 只返回判为「是」的偏颇体质（转化分 ≥ 40）。
      口径与既有实验（results/exp_qa_v2.json）保持一致，便于横向对比；
      需要「倾向是」这一档请用 judge_detail()。
    """
    return {t for t, d in judge_detail(by_pos).items() if d['level'] == '是'}


def is_pinghe(by_pos: list) -> bool:
    """国标平和质判定：平和质转化分 ≥ 60 且其他 8 种转化分均 < 30。"""
    conv = conv_scores(by_pos)
    return conv["平和质"] >= 60 and all(conv[t] < 30 for t in PIAN_TYPES)


# ---------------------------------------------------------------- 主流程

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=40, help="样本数")
    ap.add_argument("--tags", nargs="*", default=["qwen3-vl-4b", "qwen2.5-vl-3b",
                                                  "qwen2.5-vl-7b"])
    ap.add_argument("--seed", type=int, default=20261010)
    ap.add_argument("--out", default=str(OUT / "exp_qa.json"))
    args = ap.parse_args()

    rng = np.random.default_rng(args.seed)
    samples = [sample_profile(rng) for _ in range(args.n)]
    texts = [to_narrative(s) for s in samples]
    n_mention = float(np.mean([sum(1 for v in s.values() if v >= 2) for s in samples]))
    print(f"样本 {args.n} 个 ｜ 条目 {N_ITEM} 条 ｜ 平均每例提及 {n_mention:.1f} 条"
          f"（未提及 {(N_ITEM-n_mention)/N_ITEM:.0%}）\n")
    print("示例口述：")
    print("  " + texts[0][:150] + ("..." if len(texts[0]) > 150 else "") + "\n")

    specs = vc.load_specs(args.tags)
    print(f"模型 {len(specs)} 个（纯文本推理；InternVL 自定义代码必须传图，故不参与）\n")
    all_res = {}

    for spec in specs:
        tag = spec["tag"]
        print("=" * 78)
        print(f"▶ {tag}")
        try:
            ask, cls, free = vc.make_asker(spec, max_new_tokens=1024)
        except Exception as e:
            print(f"  ❌ 加载失败: {e}\n")
            continue
        print(f"  已加载 ({cls})")

        rows, t0 = [], time.time()
        for i, (s, txt) in enumerate(zip(samples, texts), 1):
            try:
                raw = ask(None, build_prompt(txt))       # ★ img=None → 纯文本
            except Exception as e:
                raw = f"<ERROR: {e}>"
            got = parse_scores(raw)
            rec = {"idx": i, "truth": [int(s[k]) for k in ITEM_IDS], "text": txt,
                   "pred": [got.get(j + 1, "MISS") for j in range(N_ITEM)], "raw": raw}
            rows.append(rec)
            if i % 10 == 0 or i == len(samples):
                print(f"  [{i:3d}/{len(samples)}]  {time.time()-t0:.0f}s")
        free()
        vc.release()

        # ---------------- 评测 ----------------
        n_parsed = sum(1 for r in rows if sum(1 for v in r["pred"] if v != "MISS") >= 20)
        ment_ok = ment_n = unin_ok = unin_n = unin_abd = 0
        pm1_ok = 0
        jac, spear = [], []
        for r in rows:
            t, p = np.asarray(r["truth"]), r["pred"]
            tv, pv = [], []
            for k in range(N_ITEM):
                v = p[k]
                if t[k] >= 2:                        # 患者提到过的条目
                    ment_n += 1
                    if v != "MISS" and v is not None:
                        ment_ok += (int(v) == int(t[k]))
                        pm1_ok += (abs(int(v) - int(t[k])) <= 1)
                        tv.append(int(t[k]))
                        pv.append(int(v))
                else:                                # 患者没提到 → 正确 = 没提/1
                    unin_n += 1
                    unin_ok += (v == "MISS" or v is None or int(v) == 1)
                    unin_abd += (v == "MISS" or v is None)
            # ★ 序数一致性：程度分是有序的，“差 1 级”和“差 4 级”不该同罪
            if len(tv) >= 4 and len(set(tv)) > 1:
                from scipy.stats import spearmanr
                rho = spearmanr(tv, pv).statistic
                if rho == rho:
                    spear.append(float(rho))
            jt, jp = judged_types(t), judged_types(np.array(
                [1 if (v == "MISS" or v is None) else int(v) for v in p]))
            jac.append(len(jt & jp) / max(len(jt | jp), 1))

        s = {
            "model": tag, "n": len(rows),
            "parse_ok_rate": round(n_parsed / len(rows), 3),
            "mentioned_acc_exact": round(ment_ok / max(ment_n, 1), 3),
            "mentioned_acc_pm1": round(pm1_ok / max(ment_n, 1), 3),
            "mentioned_spearman": round(float(np.mean(spear)), 3) if spear else None,
            "unmentioned_correct_rate": round(unin_ok / max(unin_n, 1), 3),
            "unmentioned_abstain_rate": round(unin_abd / max(unin_n, 1), 3),
            "over_inference_rate": round(1 - unin_ok / max(unin_n, 1), 3),
            "type_jaccard_mean": round(float(np.mean(jac)), 3),
            "elapsed_s": round(time.time() - t0, 1),
        }
        all_res[tag] = {"summary": s, "rows": rows}

        print(f"\n  解析成功率            = {s['parse_ok_rate']:.1%}")
        print(f"  提到过的条目 精确准确率 = {s['mentioned_acc_exact']:.1%}"
              f"   ±1 宽容准确率 = {s['mentioned_acc_pm1']:.1%}"
              f"   Spearman = {s['mentioned_spearman']}")
        print(f"  ★ 未提及条目「答对没提」= {s['unmentioned_correct_rate']:.1%}"
              f"   （平凡基线：全答未提及 = 100%，但提到条目就全错）")
        print(f"  ★ 未提及条目「老实说未提及」= {s['unmentioned_abstain_rate']:.1%}")
        print(f"  ★ 过度推断率（凭空给分）  = {s['over_inference_rate']:.1%}")
        print(f"  体质判定 Jaccard        = {s['type_jaccard_mean']:.3f}   "
              f"({s['elapsed_s']:.0f}s)\n")

    Path(args.out).write_text(json.dumps(all_res, ensure_ascii=False, indent=2),
                              encoding="utf-8")
    print("=" * 78)
    print("【「问」侧：口述 → 结构化问卷答案】")
    hdr = (f"{'模型':16s} {'提到准确':>8s} {'提到±1':>8s} {'Spearman':>9s} "
           f"{'未提及答对':>10s} {'过度推断':>9s} {'体质Jacc':>9s}")
    print(hdr)
    for tag, v in all_res.items():
        s = v["summary"]
        sp = s["mentioned_spearman"]
        print(f"{tag:16s} {s['mentioned_acc_exact']:>7.1%} {s['mentioned_acc_pm1']:>8.1%} "
              f"{sp if sp is not None else float('nan'):>9.3f} "
              f"{s['unmentioned_correct_rate']:>10.1%} "
              f"{s['over_inference_rate']:>9.1%} {s['type_jaccard_mean']:>9.3f}")
    print(f"\n★ 过度推断率 = 对患者【没提到】的条目凭空给 2~5 分 —— "
          f"这是「问」这一环的幻觉指标")
    print(f"\n明细: {args.out}")


if __name__ == "__main__":
    main()
