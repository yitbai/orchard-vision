#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""导出 ONNX 权重（在 PC / 训练机上跑，不依赖 Jetson）。

用法::

    python tools/export_onnx.py --weights models/best.pt --out models/yolov5s_orchard.onnx --nc 10

需要在训练环境里装 ``torch`` 与 ``ultralytics``（或官方 yolov5 仓库）。
导出后即可用 ``tools/build_engine.py`` 在 Jetson 上转成 TensorRT 引擎。
"""

import argparse
import shutil
from pathlib import Path


def main() -> int:
    ap = argparse.ArgumentParser(description="导出 ONNX")
    ap.add_argument("--weights", default="models/best.pt")
    ap.add_argument("--out", default="models/yolov5s_orchard.onnx")
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--nc", type=int, default=None, help="类别数（从权重读取，一般不用填）")
    ap.add_argument("--opset", type=int, default=12)
    ap.add_argument("--simplify", action="store_true", default=True)
    args = ap.parse_args()

    weights = Path(args.weights)
    if not weights.is_file():
        print("权重不存在: {}".format(weights))
        return 2

    try:
        from ultralytics import YOLO
    except ImportError:
        print("需要 ultralytics: pip install ultralytics")
        return 2

    model = YOLO(str(weights))
    if args.nc is not None and len(model.names) != args.nc:
        print("警告: 权重里是 {} 类，命令行给的是 {} 类".format(len(model.names), args.nc))
    print("类别: {}".format(model.names))

    exported = model.export(format="onnx", imgsz=args.imgsz, opset=args.opset,
                            simplify=args.simplify, dynamic=False)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    shutil.move(str(exported), str(out))
    print("已导出: {}  ({:.1f} MB)".format(out, out.stat().st_size / 1e6))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
