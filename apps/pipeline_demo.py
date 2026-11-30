#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""多进程共享内存流水线 demo —— 复现整机上的进程结构。

    [采集进程] --共享内存帧缓冲--> [推理进程] --256B 定长检测帧--> [主进程]
                     帧计数(seq)                      #...@*            解码校验

用法::

    python apps/pipeline_demo.py --mock --limit 20
    python apps/pipeline_demo.py --source assets/samples/fruit_board.jpg --limit 30
    python apps/pipeline_demo.py --source 0 --backend trt       # Jetson 上

指标：端到端帧率、单帧推理延迟、"读到半帧"比率（应接近 0）。
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from orchard_vision.config import load_config  # noqa: E402
from orchard_vision.pipeline import run_pipeline, summarize  # noqa: E402


def parse_source(value: str):
    return int(value) if value.isdigit() else value


def main() -> int:
    ap = argparse.ArgumentParser(description="orchard-vision 共享内存流水线 demo")
    ap.add_argument("--source", default="assets/samples/fruit_board.jpg")
    ap.add_argument("--config", default="configs/default.yaml")
    ap.add_argument("--backend", default="auto", choices=["auto", "trt", "onnx", "mock"])
    ap.add_argument("--limit", type=int, default=20, help="收集帧数")
    ap.add_argument("--roi", default=None)
    ap.add_argument("--fps", type=float, default=30.0, help="采集端模拟帧率")
    ap.add_argument("--mock", action="store_true", help="使用假数据后端（无需权重）")
    args = ap.parse_args()

    cfg = load_config(args.config)
    print("仓库根目录: {}".format(cfg.root))
    print("启动流水线: source={!r} backend={} roi={}".format(args.source, args.backend, args.roi))

    result = run_pipeline(cfg_path=args.config, source=parse_source(args.source),
                          backend="mock" if args.mock else args.backend,
                          limit=args.limit, roi_name=args.roi, fps=args.fps)
    frames = result["frames"]

    if not frames:
        print("没有收到任何结果帧，请检查视频源/后端。", file=sys.stderr)
        return 1

    stats = summarize(frames)
    print("\n收到 {} 帧  平均延迟 {:.2f} ms  ({:.1f} FPS)  最小 {:.2f} / 最大 {:.2f} ms".format(
        int(stats["n"]), stats["mean_ms"], stats["fps"], stats["min_ms"], stats["max_ms"]))
    print("帧头校验失败(读到半帧/串帧): {} / {}".format(result["mismatch"], len(frames)))

    print("\n最近的检测结果（从 256B 共享缓冲解码）:")
    for frame_id, latency_ms, res in frames[-5:]:
        names = ", ".join("{}({:.0f},{:.0f})".format(
            d.label, d.center[0], d.center[1]) for d in res.detections) or "无目标"
        print("  frame #{:<4} {:.1f} ms  ready={}  -> {}".format(
            frame_id, latency_ms, res.ready, names))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
