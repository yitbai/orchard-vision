# -*- coding: utf-8 -*-
"""可视化：画框 + 标签 + FPS，用于 demo 与 README 配图。"""

from __future__ import annotations

from typing import Iterable, Sequence

import cv2
import numpy as np

from .types import Detection

#: Ultralytics 调色板
_PALETTE_HEX = (
    "FF3838", "FF9D97", "FF701F", "FFB21D", "CFD231", "48F90A", "92CC17",
    "3DDB86", "1A9334", "00D4BB", "2C99A8", "00C2FF", "344593", "6473FF",
    "0018EC", "8438FF", "520085", "CB38FF", "FF95C8", "FF37C7",
)


def _hex2rgb(h: str):
    return tuple(int(h[i:i + 2], 16) for i in (0, 2, 4))


_PALETTE = [_hex2rgb(h) for h in _PALETTE_HEX]


def color_for(label: int, bgr: bool = True):
    c = _PALETTE[int(label) % len(_PALETTE)]
    return (c[2], c[1], c[0]) if bgr else c


def draw_detections(image: np.ndarray, detections: Iterable[Detection],
                    names: Sequence[str] = (), thickness: int = 2,
                    copy: bool = True) -> np.ndarray:
    """在图上画出检测框与类别，返回新图（``copy=False`` 时就地修改）。"""
    out = image.copy() if copy else image
    for det in detections:
        x1, y1, x2, y2 = det.as_int_box()
        color = color_for(det.label)
        cv2.rectangle(out, (x1, y1), (x2, y2), color, thickness=thickness, lineType=cv2.LINE_AA)
        name = names[det.label] if 0 <= det.label < len(names) else str(det.label)
        text = "{}:{:.2f}".format(name, det.score)
        (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.45, 1)
        cv2.rectangle(out, (x1, y1 - th - 4), (x1 + tw + 2, y1), color, -1, cv2.LINE_AA)
        cv2.putText(out, text, (x1 + 1, y1 - 3), cv2.FONT_HERSHEY_SIMPLEX, 0.45,
                    (255, 255, 255), 1, cv2.LINE_AA)
    return out


def draw_fps(image: np.ndarray, fps: float, copy: bool = True) -> np.ndarray:
    out = image.copy() if copy else image
    cv2.putText(out, "FPS:{:.1f}".format(fps), (7, 22), cv2.FONT_HERSHEY_SIMPLEX,
                0.7, (125, 0, 255), 2)
    return out
