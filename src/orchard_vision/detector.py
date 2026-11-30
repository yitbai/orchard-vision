# -*- coding: utf-8 -*-
"""推理后端封装。

三种后端统一成同一个接口 ``infer(image) -> List[Detection]``：

* :class:`TensorRTDetector` —— Jetson 上的正式路径（FP16/INT8，延迟最低）
* :class:`OnnxDetector`     —— 普通 PC / 无 TensorRT 环境，便于复现
* :class:`MockDetector`     —— 无权重时的占位实现，用于 CI 与流水线联调

权重与后端的对应关系见 ``docs/trt-deployment.md``。
"""

from __future__ import annotations

import time
from abc import ABC, abstractmethod
from pathlib import Path
from typing import List, Optional

import numpy as np

from .config import Config
from .postprocess import letterbox, postprocess
from .types import Detection


class BaseDetector(ABC):
    """检测器接口。"""

    labels: List[str]

    @abstractmethod
    def infer(self, image: np.ndarray) -> List[Detection]:
        """对一帧 BGR 图像做推理，返回原图坐标下的检测结果。"""

    @property
    def name(self) -> str:
        return self.__class__.__name__


class OnnxDetector(BaseDetector):
    """ONNX Runtime 后端（CPU / CUDA 均可）。"""

    def __init__(self, model_path, labels: List[str], input_size: int = 640,
                 conf_thres: float = 0.75, iou_thres: float = 0.5, providers=None):
        import onnxruntime as ort

        self.labels = labels
        self.input_size = int(input_size)
        self.conf_thres = float(conf_thres)
        self.iou_thres = float(iou_thres)
        self.session = ort.InferenceSession(str(model_path), providers=providers)
        self.input_name = self.session.get_inputs()[0].name

    def infer(self, image: np.ndarray) -> List[Detection]:
        padded, ratio, pad = letterbox(image, self.input_size)
        blob = padded[:, :, ::-1].transpose(2, 0, 1)[None]
        blob = np.ascontiguousarray(blob, dtype=np.float32) / 255.0
        pred = self.session.run(None, {self.input_name: blob})[0]
        return postprocess(pred, len(self.labels), self.conf_thres, self.iou_thres,
                           ratio, pad, image.shape[:2])


class TensorRTDetector(BaseDetector):
    """TensorRT 后端（Jetson）。

    引擎由 ``tools/build_engine.py``（``trtexec``）从 ONNX 生成，
    输入绑定为 ``(1, 3, H, W)`` FP32/FP16，输出为 ``(1, 25200, 5+nc)``。
    """

    def __init__(self, engine_path, labels: List[str], input_size: int = 640,
                 conf_thres: float = 0.75, iou_thres: float = 0.5):
        import pycuda.autoinit  # noqa: F401  初始化 CUDA context
        import pycuda.driver as cuda
        import tensorrt as trt

        self.labels = labels
        self.input_size = int(input_size)
        self.conf_thres = float(conf_thres)
        self.iou_thres = float(iou_thres)
        self._cuda = cuda

        logger = trt.Logger(trt.Logger.WARNING)
        runtime = trt.Runtime(logger)
        with open(engine_path, "rb") as f:
            self.engine = runtime.deserialize_cuda_engine(f.read())
        if self.engine is None:
            raise RuntimeError("TensorRT 引擎反序列化失败: {}".format(engine_path))

        self.context = self.engine.create_execution_context()
        self.ctx = cuda.Device(0).make_context()
        self.stream = cuda.Stream()

        self.inputs, self.outputs, self.bindings = [], [], []
        self.host_inputs, self.host_outputs = [], []
        for binding in self.engine:
            shape = tuple(self.engine.get_binding_shape(binding))
            size = int(trt.volume(shape))
            dtype = trt.nptype(self.engine.get_binding_dtype(binding))
            host = cuda.pagelocked_empty(size, dtype)
            device = cuda.mem_alloc(host.nbytes)
            self.bindings.append(int(device))
            if self.engine.binding_is_input(binding):
                self.host_inputs.append(host)
                self.inputs.append(device)
            else:
                self.host_outputs.append(host)
                self.outputs.append(device)
                self.output_shape = shape

    def __del__(self):
        try:
            self.ctx.pop()
        except Exception:  # pragma: no cover - 析构期无法保证 CUDA 状态
            pass

    def infer(self, image: np.ndarray) -> List[Detection]:
        cuda = self._cuda
        padded, ratio, pad = letterbox(image, self.input_size)
        blob = padded[:, :, ::-1].transpose(2, 0, 1)[None]
        blob = np.ascontiguousarray(blob, dtype=np.float32) / 255.0

        self.ctx.push()
        try:
            np.copyto(self.host_inputs[0], blob.ravel())
            cuda.memcpy_htod_async(self.inputs[0], self.host_inputs[0], self.stream)
            self.context.execute_async_v2(bindings=self.bindings, stream_handle=self.stream.handle)
            cuda.memcpy_dtoh_async(self.host_outputs[0], self.outputs[0], self.stream)
            self.stream.synchronize()
        finally:
            self.ctx.pop()

        pred = self.host_outputs[0].reshape(self.output_shape)
        return postprocess(pred, len(self.labels), self.conf_thres, self.iou_thres,
                           ratio, pad, image.shape[:2])


class MockDetector(BaseDetector):
    """无权重占位后端：按图像尺寸吐出固定的假框。

    只用于单测、CI 与流水线联通性检查，**不代表任何真实精度**。
    """

    def __init__(self, labels: List[str], boxes=None, latency: float = 0.0):
        self.labels = labels
        self.latency = float(latency)
        self._boxes = boxes

    def infer(self, image: np.ndarray) -> List[Detection]:
        if self.latency:
            time.sleep(self.latency)
        h, w = image.shape[:2]
        boxes = self._boxes
        if boxes is None:
            boxes = [(0.15, 0.15, 0.35, 0.35), (0.55, 0.55, 0.80, 0.80)]
        return [
            Detection(label=i % len(self.labels), score=0.99 - 0.05 * i,
                      box=(x1 * w, y1 * h, x2 * w, y2 * h))
            for i, (x1, y1, x2, y2) in enumerate(boxes)
        ]


def create_detector(cfg: Config, backend: str = "auto", **kwargs) -> BaseDetector:
    """按配置创建检测器。

    Args:
        cfg: 配置对象。
        backend: ``auto`` | ``trt`` | ``onnx`` | ``mock``。
        **kwargs: 透传给具体后端（例如 ``providers=["CPUExecutionProvider"]``）。
    """
    labels = cfg.labels()
    common = dict(labels=labels, input_size=cfg.model.input_size,
                  conf_thres=cfg.model.conf_thres, iou_thres=cfg.model.iou_thres)

    if backend == "mock":
        return MockDetector(labels=labels, **kwargs)

    if backend in ("auto", "trt"):
        engine = cfg.model.engine
        if engine is not None and Path(engine).is_file():
            return TensorRTDetector(engine, **common)
        if backend == "trt":
            raise FileNotFoundError("未找到 TensorRT 引擎: {}".format(engine))

    if backend in ("auto", "onnx"):
        onnx_path = cfg.model.onnx
        if onnx_path is not None and Path(onnx_path).is_file():
            return OnnxDetector(onnx_path, **common, **kwargs)
        if backend == "onnx":
            raise FileNotFoundError("未找到 ONNX 权重: {}".format(onnx_path))

    raise FileNotFoundError(
        "没有可用的权重（{} / {}）。\n"
        "  1) 从 Releases 下载到 models/（见 models/README.md）；或\n"
        "  2) 用 tools/export_onnx.py 导出；或\n"
        "  3) 加 --mock 参数用假数据跑通流程。".format(cfg.model.engine, cfg.model.onnx)
    )


def warmup(detector: BaseDetector, size: int = 640, runs: int = 3) -> Optional[float]:
    """预热并返回平均延迟（毫秒）。用于 benchmark 前的 JIT/显存分配。"""
    frame = np.zeros((size, size, 3), dtype=np.uint8)
    times = []
    for _ in range(runs):
        t0 = time.perf_counter()
        detector.infer(frame)
        times.append((time.perf_counter() - t0) * 1000)
    return sum(times) / len(times) if times else None
