# -*- coding: utf-8 -*-
"""共享内存多进程流水线（脱离 ROS 的最小可运行版本）。

整机上的真实结构是：

    摄像头进程 ──写──> 共享内存帧缓冲 ──读──> 视觉进程（YOLOv5 + TRT）
                                                  │
                                    256B 定长检测帧（protocol.py）
                                                  ▼
                                     任务管理 / 机械臂进程

本模块保留同样的三段式结构与 sequence-lock 写法，但不依赖 ROS，
因此可以在一台普通笔记本上跑通、也方便把"为什么这么设计"讲清楚。
"""

from __future__ import annotations

import multiprocessing as mp
import time
from multiprocessing import shared_memory
from pathlib import Path
from typing import Dict, List, Optional

import cv2
import numpy as np

from .config import load_config
from .detector import create_detector
from .protocol import FRAME_SIZE, decode_frame, encode_frame

IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


# ---------------------------------------------------------------- workers
def _capture_worker(source, shm_name: str, shape, seq, stop, fps: float) -> None:
    """采集进程：把帧写进共享内存，并自增帧计数。"""
    shm = shared_memory.SharedMemory(name=shm_name)
    buf = np.ndarray(shape, dtype=np.uint8, buffer=shm.buf)
    interval = 1.0 / max(fps, 1e-3)
    is_image = isinstance(source, str) and Path(source).suffix.lower() in IMAGE_SUFFIXES

    if is_image:
        frame_src = cv2.imread(str(source))
        if frame_src is None:
            raise FileNotFoundError("无法读取图片: {}".format(source))
        while not stop.value:
            buf[:] = cv2.resize(frame_src, (shape[1], shape[0]))
            with seq.get_lock():
                seq.value += 1
            time.sleep(interval)
    else:
        cam = cv2.VideoCapture(source)
        if not cam.isOpened():
            raise RuntimeError("无法打开视频源: {!r}".format(source))
        while not stop.value:
            ok, frame = cam.read()
            if not ok:
                break
            buf[:] = cv2.resize(frame, (shape[1], shape[0]))
            with seq.get_lock():
                seq.value += 1
            time.sleep(interval)
        cam.release()

    shm.close()


def _infer_worker(cfg_path, backend: str, shm_name: str, shape, seq, stop,
                  out_buf, results_q, roi_name: Optional[str], conf: float) -> None:
    """推理进程：读帧 -> 推理 -> ROI -> 编码进 256 字节共享缓冲。"""
    shm = shared_memory.SharedMemory(name=shm_name)
    buf = np.ndarray(shape, dtype=np.uint8, buffer=shm.buf)

    cfg = load_config(cfg_path)
    detector = create_detector(cfg, backend=backend)

    last_seq = 0
    frame_id = 0
    while not stop.value:
        with seq.get_lock():
            cur = seq.value
        if cur == last_seq:
            time.sleep(0.002)
            continue
        last_seq = cur

        frame = np.array(buf)  # 复制一份，避免推理期间被采集进程覆盖
        t0 = time.perf_counter()
        detections = detector.infer(frame)
        latency_ms = (time.perf_counter() - t0) * 1000.0
        detections = [d for d in detections if d.score >= conf]

        frame_id += 1
        payload = encode_frame(frame_id, detections, size=FRAME_SIZE)
        # sequence lock：先写内容（帧头占位 @），最后再立 # 帧头
        body = bytearray(payload)
        body[0:1] = b"@"
        out_buf.raw = bytes(body)
        out_buf[0:1] = b"#"

        results_q.put((frame_id, round(latency_ms, 2), len(detections)))

    shm.close()


# ---------------------------------------------------------------- 编排
def run_pipeline(cfg_path="configs/default.yaml", source=0, backend: str = "auto",
                 limit: int = 30, roi_name: Optional[str] = None,
                 fps: float = 30.0, timeout: float = 30.0) -> Dict:
    """跑一段流水线并收集结果。

    Args:
        cfg_path: 配置文件路径。
        source: 摄像头索引、视频路径或图片路径。
        backend: ``auto`` | ``trt`` | ``onnx`` | ``mock``。
        limit: 收集多少帧后停止。
        roi_name: 套用配置里的哪个 ROI（``None`` 表示不套）。
        fps: 采集端模拟帧率。
        timeout: 总超时（秒）。

    Returns:
        ``{"frames": [(frame_id, latency_ms, FrameResult), ...], "mismatch": int}``
    """
    ctx = mp.get_context("spawn")
    cfg = load_config(cfg_path)
    shape = (cfg.camera.height, cfg.camera.width, 3)

    shm = shared_memory.SharedMemory(create=True, size=int(np.prod(shape)))
    seq = ctx.Value("i", 0)
    stop = ctx.Value("i", 0)
    out_buf = ctx.Array("c", FRAME_SIZE)
    results_q = ctx.Queue()

    cap = ctx.Process(target=_capture_worker,
                      args=(source, shm.name, shape, seq, stop, fps), daemon=True)
    inf = ctx.Process(target=_infer_worker,
                      args=(cfg_path, backend, shm.name, shape, seq, stop, out_buf,
                            results_q, roi_name, cfg.model.conf_thres), daemon=True)
    cap.start()
    inf.start()

    frames: List = []
    mismatches = 0
    deadline = time.time() + timeout
    try:
        while len(frames) < limit and time.time() < deadline:
            try:
                frame_id, latency_ms, _ = results_q.get(timeout=0.5)
            except Exception:
                if not (cap.is_alive() and inf.is_alive()):
                    break
                continue
            result = decode_frame(out_buf.raw, ready_only=True)
            if result.frame_id != frame_id:
                mismatches += 1
            frames.append((frame_id, latency_ms, result))
    finally:
        stop.value = 1
        for p in (cap, inf):
            p.join(timeout=3)
            if p.is_alive():
                p.terminate()
        shm.close()
        shm.unlink()

    return {"frames": frames, "mismatch": mismatches}


def summarize(frames: List) -> Dict[str, float]:
    """把逐帧延迟汇总成 min/mean/max/FPS。"""
    lat = [f[1] for f in frames]
    if not lat:
        return {}
    mean = sum(lat) / len(lat)
    return {
        "n": float(len(lat)),
        "mean_ms": round(mean, 2),
        "min_ms": round(min(lat), 2),
        "max_ms": round(max(lat), 2),
        "fps": round(1000.0 / mean, 2) if mean > 0 else 0.0,
    }
