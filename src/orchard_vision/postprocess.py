# -*- coding: utf-8 -*-
"""预处理 / 后处理。

YOLOv5 ONNX 导出后输出形状为 ``(1, 25200, 5 + nc)``（xywh + obj + cls），
新版 ultralytics 导出为 ``(1, 25200, 4 + nc)``（无 obj 分支），这里两种都兼容。
"""

from __future__ import annotations

from typing import List, Sequence, Tuple

import cv2
import numpy as np

from .types import Detection

__all__ = [
    "letterbox",
    "xywh2xyxy",
    "scale_boxes",
    "nms",
    "postprocess",
]


def letterbox(image: np.ndarray, new_shape=640, color=(114, 114, 114)
              ) -> Tuple[np.ndarray, float, Tuple[float, float]]:
    """等比缩放并居中填充到 ``new_shape``（YOLO 标准预处理）。

    Returns:
        ``(padded_image, ratio, (pad_x, pad_y))``，后处理时用它把框映射回原图。
    """
    h, w = image.shape[:2]
    if isinstance(new_shape, int):
        new_shape = (new_shape, new_shape)
    new_h, new_w = int(new_shape[0]), int(new_shape[1])

    r = min(new_h / h, new_w / w)
    resized_w, resized_h = int(round(w * r)), int(round(h * r))
    dw = (new_w - resized_w) / 2
    dh = (new_h - resized_h) / 2

    if (w, h) != (resized_w, resized_h):
        image = cv2.resize(image, (resized_w, resized_h), interpolation=cv2.INTER_LINEAR)

    top, bottom = int(round(dh - 0.1)), int(round(dh + 0.1))
    left, right = int(round(dw - 0.1)), int(round(dw + 0.1))
    image = cv2.copyMakeBorder(image, top, bottom, left, right, cv2.BORDER_CONSTANT, value=color)
    return image, r, (left, top)


def xywh2xyxy(x: np.ndarray) -> np.ndarray:
    """``[cx, cy, w, h]`` -> ``[x1, y1, x2, y2]``（支持批量）。"""
    x = np.asarray(x, dtype=np.float32)
    y = np.empty_like(x)
    y[..., 0] = x[..., 0] - x[..., 2] / 2
    y[..., 1] = x[..., 1] - x[..., 3] / 2
    y[..., 2] = x[..., 0] + x[..., 2] / 2
    y[..., 3] = x[..., 1] + x[..., 3] / 2
    return y


def scale_boxes(boxes: np.ndarray, ratio: float, pad: Sequence[float],
                orig_shape: Sequence[int]) -> np.ndarray:
    """把 letterbox 坐标系下的框映射回原图并裁剪到图像内。"""
    boxes = np.asarray(boxes, dtype=np.float32).copy()
    pad_x, pad_y = float(pad[0]), float(pad[1])
    boxes[:, [0, 2]] -= pad_x
    boxes[:, [1, 3]] -= pad_y
    boxes /= max(ratio, 1e-9)
    h, w = int(orig_shape[0]), int(orig_shape[1])
    boxes[:, [0, 2]] = boxes[:, [0, 2]].clip(0, w - 1)
    boxes[:, [1, 3]] = boxes[:, [1, 3]].clip(0, h - 1)
    return boxes


def nms(boxes: np.ndarray, scores: np.ndarray, iou_thres: float = 0.5) -> List[int]:
    """标准非极大值抑制，返回保留框的下标（按分数降序）。"""
    if len(boxes) == 0:
        return []
    x1, y1, x2, y2 = boxes[:, 0], boxes[:, 1], boxes[:, 2], boxes[:, 3]
    areas = np.maximum(0.0, x2 - x1) * np.maximum(0.0, y2 - y1)
    order = scores.argsort()[::-1]
    keep: List[int] = []
    while order.size > 0:
        i = int(order[0])
        keep.append(i)
        if order.size == 1:
            break
        xx1 = np.maximum(x1[i], x1[order[1:]])
        yy1 = np.maximum(y1[i], y1[order[1:]])
        xx2 = np.minimum(x2[i], x2[order[1:]])
        yy2 = np.minimum(y2[i], y2[order[1:]])
        inter = np.maximum(0.0, xx2 - xx1) * np.maximum(0.0, yy2 - yy1)
        iou = inter / np.maximum(areas[i] + areas[order[1:]] - inter, 1e-9)
        order = order[1:][iou <= iou_thres]
    return keep


def postprocess(pred: np.ndarray, num_classes: int, conf_thres: float, iou_thres: float,
                ratio: float, pad: Sequence[float], orig_shape: Sequence[int],
                max_det: int = 300) -> List[Detection]:
    """把网络原始输出解码成原图坐标下的 :class:`Detection` 列表。

    Args:
        pred: ``(1, N, 5+nc)`` 或 ``(1, N, 4+nc)`` 或 ``(N, 5+nc)``。
        num_classes: 类别数。
        conf_thres: 置信度阈值。
        iou_thres: NMS IoU 阈值。
        ratio, pad: :func:`letterbox` 的返回值。
        orig_shape: 原图 ``(h, w)``。
        max_det: 单帧最多保留框数。
    """
    pred = np.asarray(pred, dtype=np.float32)
    if pred.ndim == 3:
        pred = pred[0]
    if pred.size == 0:
        return []

    cols = pred.shape[1]
    if cols == 5 + num_classes:  # YOLOv5: xywh, obj, cls...
        boxes_xywh = pred[:, :4]
        obj = pred[:, 4]
        cls_scores = pred[:, 5:5 + num_classes]
        labels = cls_scores.argmax(axis=1)
        scores = obj * cls_scores[np.arange(len(pred)), labels]
    elif cols == 4 + num_classes:  # YOLOv8/v11 导出: xywh, cls...
        boxes_xywh = pred[:, :4]
        cls_scores = pred[:, 4:4 + num_classes]
        labels = cls_scores.argmax(axis=1)
        scores = cls_scores[np.arange(len(pred)), labels]
    else:
        raise ValueError(
            "不支持的输出维度 {}，期望 5+nc={} 或 4+nc={}".format(cols, 5 + num_classes, 4 + num_classes)
        )

    mask = scores > conf_thres
    if not mask.any():
        return []
    boxes_xywh, scores, labels = boxes_xywh[mask], scores[mask], labels[mask]

    boxes = xywh2xyxy(boxes_xywh)
    boxes = scale_boxes(boxes, ratio, pad, orig_shape)

    # 类别感知 NMS：给不同类别的框加上偏移，避免跨类别互相抑制
    offsets = labels.astype(np.float32)[:, None] * 4096.0
    keep = nms(boxes + offsets, scores, iou_thres)[:max_det]

    return [
        Detection(label=int(labels[i]), score=float(scores[i]),
                  box=tuple(float(v) for v in boxes[i]))  # type: ignore[arg-type]
        for i in keep
    ]
