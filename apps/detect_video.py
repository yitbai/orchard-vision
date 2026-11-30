#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""视频 / 摄像头实时检测 demo（单进程版，用于演示与调参）。

用法::

    python apps/detect_video.py --source 0                    # 本机摄像头
    python apps/detect_video.py --source demo.mp4 --out runs/demo.mp4
    python apps/detect_video.py --source 0 --roi mobile_grab --mock

按 ESC / q 退出。真正的整机多进程结构见 apps/pipeline_demo.py。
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


def parse_source(value: str):
    return int(value) if value.isdigit() else value


def main() -> int:
    ap = argparse.ArgumentParser(description="orchard-vision 视频检测")
    ap.add_argument("--source", default="0", help="摄像头索引或视频路径")
    ap.add_argument("--out", default=None, help="保存结果视频（可选）")
    ap.add_argument("--config", default=None)
    ap.add_argument("--backend", default="auto", choices=["auto", "trt", "onnx", "mock"])
    ap.add_argument("--roi", default=None)
    ap.add_argument("--max-frames", type=int, default=0, help="0 表示不限")
    ap.add_argument("--mock", action="store_true", help="使用假数据后端（无需权重）")
    args = ap.parse_args()

    cfg = load_config(args.config)
    detector = create_detector(cfg, "mock" if args.mock else args.backend)
    source = parse_source(args.source)
    cap = cv2.VideoCapture(source)
    if not cap.isOpened():
        print("无法打开视频源: {!r}".format(source), file=sys.stderr)
        return 2

    writer = None
    frames = 0
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            net_input = apply_named_roi(frame, cfg.roi, args.roi) if args.roi else frame

            t0 = time.perf_counter()
            detections = detector.infer(net_input)
            latency_ms = (time.perf_counter() - t0) * 1000.0

            vis = draw_detections(frame, detections, detector.labels)
            vis = draw_fps(vis, 1000.0 / latency_ms if latency_ms > 0 else 0.0)
            cv2.imshow("orchard-vision", vis)

            if args.out:
                if writer is None:
                    h, w = vis.shape[:2]
                    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
                    writer = cv2.VideoWriter(args.out, cv2.VideoWriter_fourcc(*"mp4v"), 25, (w, h))
                writer.write(vis)

            frames += 1
            if args.max_frames and frames >= args.max_frames:
                break
            if (cv2.waitKey(1) & 0xFF) in (27, ord("q")):
                break
    finally:
        cap.release()
        if writer is not None:
            writer.release()
        cv2.destroyAllWindows()

    if frames:
        print("共处理 {} 帧".format(frames))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
