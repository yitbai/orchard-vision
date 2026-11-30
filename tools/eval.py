#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""用 ultralytics 在验证/测试集上跑 mAP，生成可直接贴进 README 的表格。

用法::

    python tools/eval.py --weights models/best.pt --data data/orchard.yaml --split test
    python tools/eval.py --weights models/best.pt --split val --out results/eval.md

注意：这里的数字必须来自真实数据集，不要手填。
"""

import argparse
from pathlib import Path


def main() -> int:
    ap = argparse.ArgumentParser(description="mAP 评测")
    ap.add_argument("--weights", default="models/best.pt")
    ap.add_argument("--data", default="data/orchard.yaml")
    ap.add_argument("--split", default="val", choices=["val", "test", "train"])
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--conf", type=float, default=0.001)
    ap.add_argument("--iou", type=float, default=0.6)
    ap.add_argument("--device", default="")
    ap.add_argument("--out", default=None, help="markdown 输出路径")
    args = ap.parse_args()

    try:
        from ultralytics import YOLO
    except ImportError:
        print("需要 ultralytics: pip install ultralytics")
        return 2

    weights = Path(args.weights)
    if not weights.is_file():
        print("权重不存在: {}".format(weights))
        return 2

    model = YOLO(str(weights))
    metrics = model.val(data=args.data, split=args.split, imgsz=args.imgsz,
                        conf=args.conf, iou=args.iou, device=args.device, verbose=False)

    box = metrics.box
    names = metrics.names
    lines = [
        "## 评测结果（{} 集，{}）".format(args.split, Path(args.data).name),
        "",
        "| 指标 | 数值 |",
        "|---|---:|",
        "| mAP@0.5 | {:.4f} |".format(box.map50),
        "| mAP@0.5:0.95 | {:.4f} |".format(box.map),
        "| Precision | {:.4f} |".format(box.mp),
        "| Recall | {:.4f} |".format(box.mr),
        "",
        "| 类别 | mAP@0.5 | mAP@0.5:0.95 |",
        "|---|---:|---:|",
    ]
    for i, name in enumerate(names.values() if isinstance(names, dict) else names):
        try:
            lines.append("| {} | {:.4f} | {:.4f} |".format(name, box.ap50[i], box.ap[i]))
        except (IndexError, TypeError):
            break

    text = "\n".join(lines)
    print(text)
    if args.out:
        out = Path(args.out)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(text + "\n", encoding="utf-8")
        print("\n已写入 {}".format(out))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
