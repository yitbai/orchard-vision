#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""把原始采集数据按 train/val/test 划分，生成 YOLOv5 训练目录。

相比比赛时手写的版本，这里去掉了硬编码路径和交互式 ``input()``，
可以直接在 CI 或脚本里调用。

用法::

    python tools/split_dataset.py --src ../raw_data --dst ../datasets/orchard \\
        --train 0.7 --val 0.15 --test 0.15 --seed 0
"""

import argparse
import random
import shutil
from pathlib import Path

IMG_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp"}


def main() -> int:
    ap = argparse.ArgumentParser(description="划分数据集")
    ap.add_argument("--src", required=True, help="原始目录，含 images/ 与 labels/")
    ap.add_argument("--dst", required=True, help="输出目录")
    ap.add_argument("--train", type=float, default=0.7)
    ap.add_argument("--val", type=float, default=0.15)
    ap.add_argument("--test", type=float, default=0.15)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--force", action="store_true", help="目标目录已存在时清空")
    args = ap.parse_args()

    if abs(args.train + args.val + args.test - 1.0) > 1e-6:
        print("train/val/test 比例之和必须为 1")
        return 2

    src = Path(args.src)
    dst = Path(args.dst)
    images = sorted(p for p in (src / "images").glob("*") if p.suffix.lower() in IMG_SUFFIXES)
    if not images:
        print("源目录没有图片: {}".format(src / "images"))
        return 2

    pairs, missing = [], []
    for img in images:
        lbl = src / "labels" / (img.stem + ".txt")
        (pairs if lbl.is_file() else missing).append((img, lbl))
    if missing:
        print("有 {} 张图片没有对应标签，已跳过，例如: {}".format(
            len(missing), missing[0][0].name))

    random.Random(args.seed).shuffle(pairs)
    n = len(pairs)
    n_train = int(n * args.train)
    n_val = int(n * args.val)
    buckets = {
        "train": pairs[:n_train],
        "val": pairs[n_train:n_train + n_val],
        "test": pairs[n_train + n_val:],
    }

    for split, items in buckets.items():
        img_dir = dst / "images" / split
        lbl_dir = dst / "labels" / split
        if dst.exists() and args.force:
            shutil.rmtree(img_dir, ignore_errors=True)
            shutil.rmtree(lbl_dir, ignore_errors=True)
        img_dir.mkdir(parents=True, exist_ok=True)
        lbl_dir.mkdir(parents=True, exist_ok=True)
        for img, lbl in items:
            shutil.copy2(img, img_dir / img.name)
            shutil.copy2(lbl, lbl_dir / lbl.name)
        print("{}: {} 张 -> {}".format(split, len(items), img_dir))

    print("\n完成，共 {} 张。别忘了在 data/orchard.yaml 里把 path 指向 {}。".format(n, dst))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
