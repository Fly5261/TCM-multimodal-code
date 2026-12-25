#!/usr/bin/env python3
"""舌体分割基线 —— 第 3 章的"部位识别"任务。

为什么做这个
    这是本项目里**唯一有真值标注**的任务（BioHit 300 张 GT mask），
    因此也是唯一能给出"准确率/精度数字"的任务 ——
    对应同导师往届论文（冀禹）那种"我的方法比 baseline 提升 X%"的形态。

对比设计（★ 论文要的就是这张表）
    基线1  全图预测（把所有像素都当舌体）      —— 最笨的基线
    基线2  训练集平均形状（固定一个形状）      —— 强一些的平凡基线
    本文   U-Net（从头训，无预训练权重）        —— 待评估

    评价：IoU / Dice（分割任务的标准指标）

为什么从头训（不用预训练编码器）
    环境里 huggingface.co 不通，timm 的预训练权重下不下来。
    而这个任务很简单（前景占比 0.217、形状规整），从头训的 U-Net 足够。

用法：
    python scripts/train_tongue_seg.py --quick        # 冒烟（3 epoch）
    python scripts/train_tongue_seg.py                # 完整训练
    python scripts/train_tongue_seg.py --epochs 150
"""

import argparse
import json
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.transforms.functional as TF
from PIL import Image
from torch.utils.data import DataLoader, Dataset

HERE = Path(__file__).resolve().parent
BASE = HERE.parent
DS = BASE / "data/external/TongeImageDataset-master/extracted/TongeImageDataset"
SRC, MASK = DS / "dataset", DS / "groundtruth/mask"
OUT = BASE / "results"
SIZE = (384, 288)          # (W, H)
MEAN, STD = 0.5, 0.5


# ---------------------------------------------------------------- 数据

class TongueSeg(Dataset):
    def __init__(self, names, train=False):
        self.names = names
        self.train = train

    def __len__(self):
        return len(self.names)

    def __getitem__(self, i):
        n = self.names[i]
        img = Image.open(SRC / n).convert("RGB")
        msk = Image.open(MASK / n).convert("L")
        if self.train:                      # 几何变换必须同步作用于图与掩码
            if random.random() < 0.5:
                img, msk = TF.hflip(img), TF.hflip(msk)
            if random.random() < 0.5:
                a = random.uniform(-10, 10)
                img, msk = TF.rotate(img, a, fill=0), TF.rotate(msk, a, fill=0)
            if random.random() < 0.3:
                img = TF.adjust_brightness(img, random.uniform(0.8, 1.2))
        img = TF.resize(img, (SIZE[1], SIZE[0]))
        msk = TF.resize(msk, (SIZE[1], SIZE[0]), interpolation=TF.InterpolationMode.NEAREST)
        x = TF.normalize(TF.to_tensor(img), [MEAN] * 3, [STD] * 3)
        y = (TF.to_tensor(msk) > 0.5).float()
        return x, y, n


# ---------------------------------------------------------------- 模型

class DoubleConv(nn.Module):
    def __init__(self, cin, cout):
        super().__init__()
        self.b = nn.Sequential(
            nn.Conv2d(cin, cout, 3, padding=1, bias=False),
            nn.BatchNorm2d(cout), nn.ReLU(inplace=True),
            nn.Conv2d(cout, cout, 3, padding=1, bias=False),
            nn.BatchNorm2d(cout), nn.ReLU(inplace=True))

    def forward(self, x):
        return self.b(x)


class UNet(nn.Module):
    """经典 U-Net：4 次下采样 + 4 次上采样 + 跳跃连接。"""

    def __init__(self, base=32):
        super().__init__()
        b = base
        self.pool = nn.MaxPool2d(2)
        self.d1, self.d2 = DoubleConv(3, b), DoubleConv(b, b * 2)
        self.d3, self.d4 = DoubleConv(b * 2, b * 4), DoubleConv(b * 4, b * 8)
        self.bott = DoubleConv(b * 8, b * 16)
        self.u4 = nn.ConvTranspose2d(b * 16, b * 8, 2, 2)
        self.c4 = DoubleConv(b * 16, b * 8)
        self.u3 = nn.ConvTranspose2d(b * 8, b * 4, 2, 2)
        self.c3 = DoubleConv(b * 8, b * 4)
        self.u2 = nn.ConvTranspose2d(b * 4, b * 2, 2, 2)
        self.c2 = DoubleConv(b * 4, b * 2)
        self.u1 = nn.ConvTranspose2d(b * 2, b, 2, 2)
        self.c1 = DoubleConv(b * 2, b)
        self.head = nn.Conv2d(b, 1, 1)

    def forward(self, x):
        s1 = self.d1(x)
        s2 = self.d2(self.pool(s1))
        s3 = self.d3(self.pool(s2))
        s4 = self.d4(self.pool(s3))
        x = self.bott(self.pool(s4))
        x = self.c4(torch.cat([self.u4(x), s4], 1))
        x = self.c3(torch.cat([self.u3(x), s3], 1))
        x = self.c2(torch.cat([self.u2(x), s2], 1))
        x = self.c1(torch.cat([self.u1(x), s1], 1))
        return self.head(x)


# ---------------------------------------------------------------- 指标

@torch.no_grad()
def iou_dice(pred, gt, eps=1e-6):
    """pred/gt: bool tensor (N,H,W)"""
    inter = (pred & gt).flatten(1).sum(1).float()
    union = (pred | gt).flatten(1).sum(1).float()
    s = pred.flatten(1).sum(1).float() + gt.flatten(1).sum(1).float()
    iou = ((inter + eps) / (union + eps)).mean().item()
    dice = ((2 * inter + eps) / (s + eps)).mean().item()
    return iou, dice


# ---------------------------------------------------------------- 主流程

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=80)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--base", type=int, default=32)
    ap.add_argument("--quick", action="store_true", help="冒烟：3 epoch + 小样本")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()
    if args.quick:
        args.epochs, args.batch = 3, 4

    random.seed(args.seed); np.random.seed(args.seed); torch.manual_seed(args.seed)
    dev = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

    names = sorted([p.name for p in SRC.glob("*.bmp")])
    if args.quick:
        names = names[:60]
    rng = np.random.default_rng(args.seed)
    idx = rng.permutation(len(names))
    n_tr, n_va = int(len(names) * 0.7), int(len(names) * 0.15)
    tr = [names[i] for i in idx[:n_tr]]
    va = [names[i] for i in idx[n_tr:n_tr + n_va]]
    te = [names[i] for i in idx[n_tr + n_va:]]
    print(f"数据划分: 训练 {len(tr)} / 验证 {len(va)} / 测试 {len(te)}")
    print(f"设备: {dev} ｜ 输入 {SIZE} ｜ epoch {args.epochs} ｜ batch {args.batch}\n")

    ld_tr = DataLoader(TongueSeg(tr, True), batch_size=args.batch, shuffle=True,
                       num_workers=4, drop_last=True)
    ld_va = DataLoader(TongueSeg(va), batch_size=args.batch, num_workers=4)
    ld_te = DataLoader(TongueSeg(te), batch_size=args.batch, num_workers=4)

    model = UNet(args.base).to(dev)
    n_par = sum(p.numel() for p in model.parameters())
    print(f"U-Net 参数量: {n_par/1e6:.2f} M")

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, args.epochs)

    log, best = [], -1.0
    for ep in range(1, args.epochs + 1):
        model.train()
        tl = 0.0
        t0 = time.time()
        for x, y, _ in ld_tr:
            x, y = x.to(dev), y.to(dev)
            out = model(x)
            bce = F.binary_cross_entropy_with_logits(out, y)
            p = torch.sigmoid(out)
            inter = (p * y).sum()
            dice_loss = 1 - (2 * inter + 1) / (p.sum() + y.sum() + 1)
            loss = bce + dice_loss
            opt.zero_grad(); loss.backward(); opt.step()
            tl += loss.item()
        sched.step()

        model.eval()
        v_iou, v_dice = [], []
        with torch.no_grad():
            for x, y, _ in ld_va:
                x, y = x.to(dev), y.to(dev)
                pr = torch.sigmoid(model(x)) > 0.5
                i, d = iou_dice(pr.cpu(), y.cpu().bool())
                v_iou.append(i); v_dice.append(d)
        v_iou, v_dice = float(np.mean(v_iou)), float(np.mean(v_dice))
        log.append({"epoch": ep, "loss": round(tl / max(len(ld_tr), 1), 4),
                    "val_iou": round(v_iou, 4), "val_dice": round(v_dice, 4)})
        if v_iou > best:
            best = v_iou
            torch.save(model.state_dict(), OUT / "_seg_best.pt")
        if ep % max(args.epochs // 10, 1) == 0 or ep == 1:
            print(f"  ep{ep:3d}  loss={tl/max(len(ld_tr),1):.4f}  "
                  f"val_IoU={v_iou:.4f}  val_Dice={v_dice:.4f}  "
                  f"({time.time()-t0:.0f}s)")

    # ---------------- 测试集评估 ----------------
    print("\n测试集评估 ...")
    model.load_state_dict(torch.load(OUT / "_seg_best.pt", map_location=dev))
    model.eval()

    # 基线2：训练集平均形状（固定预测）
    acc = None
    with torch.no_grad():
        for _, y, _ in DataLoader(TongueSeg(tr), batch_size=8):
            acc = y if acc is None else torch.cat([acc, y])
    avg_shape = (acc.mean(0) > 0.5).unsqueeze(0)          # (1,H,W)

    res = {"ours": [], "all_fg": [], "avg_shape": []}
    previews = []
    with torch.no_grad():
        for x, y, nm in ld_te:
            x_d, y_b = x.to(dev), y.bool()
            pr = torch.sigmoid(model(x_d)) > 0.5
            for k in range(y.shape[0]):
                ones = torch.ones_like(y_b[k])
                i1, d1 = iou_dice(pr[k:k+1].cpu(), y_b[k:k+1])
                i2, d2 = iou_dice(ones[None], y_b[k:k+1])
                i3, d3 = iou_dice(avg_shape.bool(), y_b[k:k+1])
                res["ours"].append({"file": nm[k], "iou": i1, "dice": d1})
                res["all_fg"].append({"file": nm[k], "iou": i2, "dice": d2})
                res["avg_shape"].append({"file": nm[k], "iou": i3, "dice": d3})
            if len(previews) < 6:
                previews.append((x, y, pr.cpu()))

    def agg(k):
        return (float(np.mean([r["iou"] for r in res[k]])),
                float(np.mean([r["dice"] for r in res[k]])))

    oi, od = agg("ours"); ai, ad = agg("all_fg"); gi, gd = agg("avg_shape")
    print("\n" + "=" * 72)
    print("【舌体分割结果 · 测试集】")
    print(f"{'方法':28s} {'IoU':>10s} {'Dice':>10s}")
    print("-" * 72)
    print(f"{'基线1 全图预测':28s} {ai:>10.4f} {ad:>10.4f}")
    print(f"{'基线2 训练集平均形状':28s} {gi:>10.4f} {gd:>10.4f}")
    print(f"{'本文 U-Net (从头训)':28s} {oi:>10.4f} {od:>10.4f}")
    print("-" * 72)
    print(f"{'相对基线2 提升':28s} {oi-gi:>+10.4f} {od-gd:>+10.4f}")
    print("=" * 72)

    # ---------------- 可视化 ----------------
    rows = previews[:6]
    sheet = Image.new("RGB", (3 * SIZE[0], SIZE[1] * len(rows)), "white")
    for r, (x, y, pr) in enumerate(rows):
        for c, t in enumerate([x[0], y[0], pr[0].float()]):
            im = TF.to_pil_image(t.clamp(0, 1).repeat(3, 1, 1) if t.shape[0] == 1
                                 else (t * STD + MEAN).clamp(0, 1))
            sheet.paste(im, (c * SIZE[0], r * SIZE[1]))
    sheet.save(OUT / "_seg_preview.png")

    out = {"n_train": len(tr), "n_val": len(va), "n_test": len(te),
           "size": SIZE, "params_M": round(n_par / 1e6, 2),
           "epochs": args.epochs,
           "baseline_all_fg": {"iou": round(ai, 4), "dice": round(ad, 4)},
           "baseline_avg_shape": {"iou": round(gi, 4), "dice": round(gd, 4)},
           "ours_unet": {"iou": round(oi, 4), "dice": round(od, 4)},
           "improvement_over_avg_shape": {"iou": round(oi - gi, 4), "dice": round(od - gd, 4)},
           "log": log, "per_image": res["ours"]}
    (OUT / "seg_results.json").write_text(json.dumps(out, ensure_ascii=False, indent=2),
                                          encoding="utf-8")
    print(f"\n已保存: {OUT/'seg_results.json'}")
    print(f"已保存: {OUT/'_seg_preview.png'}  (左:原图 中:GT 右:预测)")
    return oi


if __name__ == "__main__":
    main()
