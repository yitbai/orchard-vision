# -*- coding: utf-8 -*-
"""检测结果跨进程分发协议。

背景
----
整机是"多进程 + 共享内存"架构：视觉进程把检测结果写进一块 256 字节的
固定缓冲区，任务管理/机械臂进程直接读，不需要队列、不需要 socket。

协议（ASCII，定长 256 字节，``*`` 填充）
--------------------------------------
::

    #<frame_id>@<n>@<label>@<x1>@<y1>@<x2>@<y2>@ ... @*

    #   帧头，表示该帧已写完（读到 @ 表示还在写，读方应丢弃）
    *   帧尾 / 填充符
    @   字段分隔符

设计要点
--------
* **定长 + 就地写**：写方改写缓冲区最后一个字节为 ``*``，再改首字节为
  ``#``，读方以首字节判断完整性，避免读到"半帧"。这是典型的
  sequence-lock 简化版（单写单读、无锁）。
* **无 numpy / 无 pickle**：跨进程、跨语言（C++ 也能解析），启动开销为零。
* **容量有限**：256 字节放不下所有目标时，从末尾丢弃超出的目标并
  重算目标数（按 320x240 画幅、3 位像素坐标估算，单目标约 30 字节，
  约可容纳 8 个）。
"""

from __future__ import annotations

from typing import Iterable, List, Sequence, Tuple

from .types import Box, Detection, FrameResult

FRAME_SIZE = 256
HEAD = "#"
TAIL = "*"
SEP = "@"


def _fmt_box(box: Sequence[float]) -> str:
    x1, y1, x2, y2 = (int(round(float(v))) for v in box)
    return SEP.join(str(v) for v in (x1, y1, x2, y2))


def encode_frame(frame_id: int, detections: Iterable[Detection], size: int = FRAME_SIZE) -> bytes:
    """把一帧检测结果编码成定长字节串。

    Args:
        frame_id: 帧序号。
        detections: 检测结果（只用到 label 与 box，score 不进协议）。
        size: 缓冲区大小，默认 256。

    Returns:
        长度为 ``size`` 的字节串，未用满的部分用 ``*`` 填充。

    Raises:
        ValueError: 连帧头都放不下（``size`` 过小）。
    """
    dets: List[Detection] = list(detections)

    while True:
        text = HEAD + str(int(frame_id)) + SEP + str(len(dets)) + SEP
        for d in dets:
            text += str(int(d.label)) + SEP + _fmt_box(d.box) + SEP
        text += TAIL
        if len(text) <= size:
            return text.encode("ascii").ljust(size, TAIL.encode("ascii"))
        if not dets:
            raise ValueError("缓冲区 {} 字节放不下帧头: {!r}".format(size, text))
        dets.pop()


def decode_frame(buf, ready_only: bool = True) -> FrameResult:
    """解码共享内存中的定长缓冲区。

    Args:
        buf: 字节串 / bytearray / memoryview。
        ready_only: 为 True 时，未写完的帧（首字节为 ``@``）返回空结果。

    Returns:
        FrameResult；``ready=False`` 表示读到了半帧。
    """
    if hasattr(buf, "raw"):  # multiprocessing.Array('c', N) / memoryview 包装
        buf = buf.raw
    raw = bytes(buf) if not isinstance(buf, (bytes, bytearray, memoryview)) else bytes(buf)
    text = raw.decode("ascii", "ignore").rstrip("\x00").strip()
    if not text:
        return FrameResult(ready=False)
    if text[0] not in (HEAD, SEP):
        return FrameResult(ready=False)
    if ready_only and text[0] != HEAD:
        return FrameResult(ready=False)

    end = text.find(TAIL)
    if end < 0:
        return FrameResult(ready=False)

    fields = [f for f in text[1:end].split(SEP)]
    while fields and fields[-1] == "":
        fields.pop()
    if len(fields) < 2:
        return FrameResult(ready=False)

    try:
        frame_id = int(float(fields[0]))
        declared = int(fields[1])
    except ValueError:
        return FrameResult(ready=False)

    rest = fields[2:]
    detections: List[Detection] = []
    for i in range(0, len(rest), 5):
        group = rest[i:i + 5]
        if len(group) < 5:
            break
        try:
            label = int(float(group[0]))
            box: Box = tuple(float(v) for v in group[1:5])  # type: ignore[assignment]
        except ValueError:
            break
        detections.append(Detection(label=label, score=0.0, box=box))

    if len(detections) > declared:
        detections = detections[:declared]
    return FrameResult(frame_id=frame_id, detections=detections, ready=True)


def encode_pairs(frame_id: int, pairs: Iterable[Tuple[int, Tuple[int, int, int, int]]],
                 size: int = FRAME_SIZE) -> bytes:
    """便捷接口：用 ``(label, box)`` 直接编码（测试与 C++ 侧对照用）。"""
    return encode_frame(
        frame_id,
        [Detection(label=int(lbl), score=0.0, box=tuple(map(float, box))) for lbl, box in pairs],
        size=size,
    )
