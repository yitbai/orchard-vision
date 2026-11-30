#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""端到端延迟/吞吐 benchmark，生成 README 用的性能表。

用法::

    python tools/benchmark.py --source assets/samples/fruit_board.jpg --runs 200 \\
        --out results/bench.md
    python tools/benchmark.py --source 0 --backend trt --warmup 10 --runs 100

在 Jetson 上跑之前建议先锁频：``sudo nvpmodel -m 0 && sudo jetson_clocks``，
否则数字会被动态调频拉低，且不同次测试之间不可比。
"""

import argparse
import platform
import statistics
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import cv2  # noqa: E402

from orchard_vision.config import load_config  # noqa: E402
from orchard_vision.detector import create_detector  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser(description="延迟 benchmark")
    ap.add_argument("--source", default="assets/samples/fruit_board.jpg")
    ap.add_argument("--backend", default="auto", choices=["auto", "trt", "onnx", "mock"])
    ap.add_argument("--warmup", type=int, default=10)
    ap.add_argument("--runs", type=int, default=100)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    image = cv2.imread(args.source)
    if image is None:
        print("无法读取: {}".format(args.source))
        return 2

    cfg = load_config()
    detector = create_detector(cfg, args.backend)

    print("后端: {}  预热 {} 次 ...".format(detector.name, args.warmup))
    for _ in range(args.warmup):
        detector.infer(image)

    latencies = []
    for _ in range(args.runs):
        t0 = time.perf_counter()
        detections = detector.infer(image)
        latencies.append((time.perf_counter() - t0) * 1000.0)

    mean = statistics.fmean(latencies)
    p50 = statistics.median(latencies)
    p95 = sorted(latencies)[int(len(latencies) * 0.95) - 1]
    fps = 1000.0 / mean

    lines = [
        "| 项目 | 数值 |",
        "|---|---:|",
        "| 后端 | {} |".format(detector.name),
        "| 输入分辨率 | {}x{} |".format(image.shape[1], image.shape[0]),
        "| 测试次数 | {} |".format(args.runs),
        "| 平均延迟 | {:.2f} ms |".format(mean),
        "| P50 延迟 | {:.2f} ms |".format(p50),
        "| P95 延迟 | {:.2f} ms |".format(p95),
        "| 吞吐 | {:.1f} FPS |".format(fps),
        "| 每帧检出 | {} |".format(len(detections)),
        "| 平台 | {} {} |".format(platform.system(), platform.machine()),
    ]
    text = "\n".join(lines)
    print("\n" + text)

    if args.out:
        out = Path(args.out)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(text + "\n", encoding="utf-8")
        print("\n已写入 {}".format(out))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
