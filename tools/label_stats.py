#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""统计 YOLO 数据集规模与类别分布，直接生成 README 里能用的表格。

数据集目录约定（见 data/README.md）::

    datasets/orchard/
      images/{train,val,test}/*.jpg
      labels/{train,val,test}/*.txt     # 每行: cls cx cy w h（归一化）

用法::

    python tools/label_stats.py --root ../datasets/orchard --names data/labels.txt
    python tools/label_stats.py --root ../datasets/orchard --markdown
"""

import argparse
from collections import Counter, defaultdict
from pathlib import Path

SPLITS = ("train", "val", "test")


def load_names(path):
    lines = [ln.strip() for ln in Path(path).read_text(encoding="utf-8").splitlines() if ln.strip()]
    return lines[1:] if lines else []


def scan(root: Path, split: str):
    label_dir = root / "labels" / split
    image_dir = root / "images" / split
    counts = Counter()
    boxes = 0
    files = 0
    if label_dir.is_dir():
        for txt in sorted(label_dir.glob("*.txt")):
            files += 1
            for line in txt.read_text(encoding="utf-8", errors="ignore").splitlines():
                parts = line.split()
                if len(parts) >= 5:
                    counts[int(float(parts[0]))] += 1
                    boxes += 1
    images = len(list(image_dir.glob("*"))) if image_dir.is_dir() else 0
    return {"images": images, "label_files": files, "boxes": boxes, "counts": counts}


def main() -> int:
    ap = argparse.ArgumentParser(description="数据集统计")
    ap.add_argument("--root", default="../datasets/orchard")
    ap.add_argument("--names", default="data/labels.txt")
    ap.add_argument("--markdown", action="store_true", help="输出 markdown 表格")
    args = ap.parse_args()

    root = Path(args.root)
    if not root.is_dir():
        print("数据集目录不存在: {}".format(root))
        return 2
    names = load_names(args.names)

    stats = {s: scan(root, s) for s in SPLITS}
    total = defaultdict(int)
    for s in SPLITS:
        for k, v in stats[s]["counts"].items():
            total[k] += v

    if args.markdown:
        print("| 类别 | 名称 | train | val | test | 合计 |")
        print("|---:|---|---:|---:|---:|---:|")
        for idx in range(len(names)):
            row = [str(stats[s]["counts"].get(idx, 0)) for s in SPLITS]
            print("| {} | {} | {} | {} |".format(idx, names[idx], " | ".join(row), sum(map(int, row))))
        print("| | **合计** | {} | {} | {} | **{}** |".format(
            stats["train"]["boxes"], stats["val"]["boxes"], stats["test"]["boxes"],
            sum(total.values())))
        print("\n| 划分 | 图片数 | 标注框 | 平均每图 |")
        print("|---|---:|---:|---:|")
        for s in SPLITS:
            n, b = stats[s]["images"], stats[s]["boxes"]
            print("| {} | {} | {} | {:.1f} |".format(s, n, b, b / n if n else 0))
    else:
        for s in SPLITS:
            st = stats[s]
            print("[{}] images={} label_files={} boxes={}".format(
                s, st["images"], st["label_files"], st["boxes"]))
        print("\n类别分布:")
        for idx, name in enumerate(names):
            print("  {:2d} {:<18} {}".format(idx, name, total.get(idx, 0)))
        missing = [names[i] for i in range(len(names)) if not total.get(i)]
        if missing:
            print("\n注意: 以下类别没有标注 -> {}".format(", ".join(missing)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
