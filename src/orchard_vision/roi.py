# -*- coding: utf-8 -*-
"""ROI 蒙版。

原始代码里是几段硬编码的 ``img[40:180, 40:180] = 255``。比赛中这些区域
靠"对着摄像头画面量像素"调出来，属于典型的一次性魔法数字，换个机位就失效。

这里改成：矩形写在 ``configs/default.yaml`` 的 ``roi`` 段，代码负责按实际
画幅缩放，并保留"区域外置黑"的语义（夹爪/托盘等干扰物直接看不见）。
"""

from __future__ import annotations

from typing import Dict, Iterable, Sequence, Tuple

import numpy as np

Rect = Tuple[int, int, int, int]

#: 配置里的矩形以这个参考画幅为准
REFERENCE_SIZE: Tuple[int, int] = (320, 240)  # (w, h)


def scale_rects(rects: Iterable[Rect], shape: Sequence[int],
                reference: Tuple[int, int] = REFERENCE_SIZE) -> list:
    """把参考画幅下的矩形缩放到实际画幅 ``shape=(h, w)``。"""
    h, w = int(shape[0]), int(shape[1])
    ref_w, ref_h = reference
    sx, sy = w / ref_w, h / ref_h
    scaled = []
    for x1, y1, x2, y2 in rects:
        scaled.append((
            int(round(x1 * sx)), int(round(y1 * sy)),
            int(round(x2 * sx)), int(round(y2 * sy)),
        ))
    return scaled


def build_mask(shape: Sequence[int], rects: Iterable[Rect],
               reference: Tuple[int, int] = REFERENCE_SIZE) -> np.ndarray:
    """生成布尔蒙版：矩形内 True。"""
    h, w = int(shape[0]), int(shape[1])
    mask = np.zeros((h, w), dtype=bool)
    for x1, y1, x2, y2 in scale_rects(rects, shape, reference):
        mask[max(0, y1):min(h, y2), max(0, x1):min(w, x2)] = True
    return mask


def apply_roi(image: np.ndarray, rects: Iterable[Rect],
              reference: Tuple[int, int] = REFERENCE_SIZE) -> np.ndarray:
    """返回 ROI 之外的像素被置黑的新图（不修改入参）。"""
    mask = build_mask(image.shape[:2], rects, reference)
    out = np.zeros_like(image)
    out[mask] = image[mask]
    return out


def apply_named_roi(image: np.ndarray, roi: Dict[str, list], name: str,
                    reference: Tuple[int, int] = REFERENCE_SIZE) -> np.ndarray:
    """按配置里的名字套用 ROI；名字不存在时抛 ``KeyError``。"""
    return apply_roi(image, roi[name], reference)
