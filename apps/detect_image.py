#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""单张图片检测 demo。

用法::

    python apps/detect_image.py --source assets/samples/fruit_board.jpg --out runs/demo.jpg
    python apps/detect_image.py --mock          # 没有权重时验证链路

输出：带检测框的图片 + 终端表格。
"""

import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import cv2  # noqa: E402

from orchard_vision.config import load_config  # noqa: E402
from orchard_vision.detector import create_detector  # noqa: E402
from orchard_vision.roi import apply_named_roi  # noqa: E402
from orchard_vision.visualize import draw_detections, draw_fps  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser(description="orchard-vision 单图检测")
    ap.add_argument("--source", default="assets/samples/fruit_board.jpg", help="输入图片")
    ap.add_argument("--out", default="runs/demo_image.jpg", help="输出图片")
    ap.add_argument("--config", default=None, help="配置文件，默认 configs/default.yaml")
    ap.add_argument("--backend", default="auto", choices=["auto", "trt", "onnx", "mock"])
    ap.add_argument("--roi", default=None, help="ROI 名称，如 mobile_grab")
    ap.add_argument("--conf", type=float, default=None, help="覆盖置信度阈值")
    ap.add_argument("--mock", action="store_true", help="使用假数据后端（无需权重）")
    ap.add_argument("--no-show", action="store_true", help="不弹窗")
    args = ap.parse_args()

    cfg = load_config(args.config)
    backend = "mock" if args.mock else args.backend
    if args.conf is not None:
        cfg.model.conf_thres = args.conf

    image = cv2.imread(args.source)
    if image is None:
        print("无法读取图片: {}".format(args.source), file=sys.stderr)
        return 2

    detector = create_detector(cfg, backend)
    roi_applied = args.roi
    net_input = apply_named_roi(image, cfg.roi, args.roi) if args.roi else image

    t0 = time.perf_counter()
    detections = detector.infer(net_input)
    latency_ms = (time.perf_counter() - t0) * 1000.0

    out = draw_detections(image, detections, detector.labels)
    out = draw_fps(out, 1000.0 / latency_ms if latency_ms > 0 else 0.0)

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_path), out)

    print("后端: {}   图像: {}x{}   ROI: {}".format(
        detector.name, image.shape[1], image.shape[0], roi_applied or "无"))
    print("延迟: {:.2f} ms   检出: {} 个".format(latency_ms, len(detections)))
    for det in detections:
        name = detector.labels[det.label] if det.label < len(detector.labels) else str(det.label)
        cx, cy = det.center
        print("  - {:<16} conf={:.3f}  bbox=({:.0f},{:.0f},{:.0f},{:.0f})  center=({:.0f},{:.0f})".format(
            name, det.score, *det.box, cx, cy))
    print("已保存: {}".format(out_path))

    if not args.no_show:
        cv2.imshow("orchard-vision", out)
        cv2.waitKey(0)
        cv2.destroyAllWindows()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
