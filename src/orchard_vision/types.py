# -*- coding: utf-8 -*-
"""核心数据结构。"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Tuple

Box = Tuple[float, float, float, float]


@dataclass(frozen=True)
class Detection:
    """一个检测框。

    Attributes:
        label: 类别 id，对应 ``data/labels.txt`` 的行号（从 0 开始）。
        score: 置信度 0~1。
        box: ``(x1, y1, x2, y2)`` 像素坐标，相对原图。
    """

    label: int
    score: float
    box: Box

    @property
    def center(self) -> Tuple[float, float]:
        x1, y1, x2, y2 = self.box
        return (x1 + x2) / 2.0, (y1 + y2) / 2.0

    @property
    def area(self) -> float:
        x1, y1, x2, y2 = self.box
        return max(0.0, x2 - x1) * max(0.0, y2 - y1)

    def as_int_box(self) -> Tuple[int, int, int, int]:
        x1, y1, x2, y2 = self.box
        return int(round(x1)), int(round(y1)), int(round(x2)), int(round(y2))


@dataclass
class FrameResult:
    """一帧的检测结果。

    Attributes:
        frame_id: 帧序号（机器人侧用它判断结果是否为新帧）。
        detections: 检测框列表。
        ready: 该帧是否已写完整。共享内存里读到半帧时为 False。
    """

    frame_id: int = 0
    detections: List[Detection] = field(default_factory=list)
    ready: bool = True

    def __len__(self) -> int:
        return len(self.detections)

    def labels(self) -> List[int]:
        return [d.label for d in self.detections]
