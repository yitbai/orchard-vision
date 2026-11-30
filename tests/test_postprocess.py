# -*- coding: utf-8 -*-
"""后处理单测：letterbox / 坐标还原 / NMS / 输出解码。"""

import numpy as np
import pytest

from orchard_vision.postprocess import (
    letterbox,
    nms,
    postprocess,
    scale_boxes,
    xywh2xyxy,
)


def test_xywh2xyxy():
    out = xywh2xyxy(np.array([[50, 60, 20, 40]], dtype=np.float32))
    assert out.tolist() == [[40.0, 40.0, 60.0, 80.0]]


def test_letterbox_preserves_ratio_and_pads():
    img = np.zeros((480, 640, 3), dtype=np.uint8)
    padded, r, pad = letterbox(img, 640)
    assert padded.shape == (640, 640, 3)
    assert pytest.approx(r) == 1.0
    assert pad == (0, 80)


def test_letterbox_square_input_no_pad():
    img = np.zeros((320, 320, 3), dtype=np.uint8)
    padded, r, pad = letterbox(img, 640)
    assert padded.shape == (640, 640, 3)
    assert pytest.approx(r) == 2.0
    assert pad == (0, 0)


def test_scale_boxes_roundtrip_with_letterbox():
    img = np.zeros((480, 640, 3), dtype=np.uint8)
    _, r, pad = letterbox(img, 640)
    original = np.array([[100.0, 120.0, 300.0, 400.0]], dtype=np.float32)
    # 正向：原图 -> letterbox 坐标系
    forward = original * r
    forward[:, [0, 2]] += pad[0]
    forward[:, [1, 3]] += pad[1]
    back = scale_boxes(forward, r, pad, img.shape[:2])
    assert np.allclose(back, original, atol=1.0)


def test_scale_boxes_clips_to_image():
    boxes = np.array([[-50.0, -50.0, 9999.0, 9999.0]], dtype=np.float32)
    out = scale_boxes(boxes, 1.0, (0, 0), (240, 320))
    assert out[0].tolist() == [0.0, 0.0, 319.0, 239.0]


def test_nms_removes_duplicate():
    boxes = np.array([
        [0, 0, 100, 100],
        [5, 5, 105, 105],
        [200, 200, 300, 300],
    ], dtype=np.float32)
    scores = np.array([0.9, 0.8, 0.7], dtype=np.float32)
    keep = nms(boxes, scores, 0.5)
    assert keep == [0, 2]


def test_nms_empty():
    assert nms(np.zeros((0, 4), np.float32), np.zeros((0,), np.float32), 0.5) == []


def _pred_v5(nc, rows):
    """构造 YOLOv5 布局输出 (1, N, 5+nc)。"""
    arr = np.zeros((1, len(rows), 5 + nc), dtype=np.float32)
    for i, (cx, cy, w, h, obj, cls) in enumerate(rows):
        arr[0, i, :4] = [cx, cy, w, h]
        arr[0, i, 4] = obj
        arr[0, i, 5 + cls] = 0.9
    return arr


def test_postprocess_v5_layout():
    pred = _pred_v5(10, [(320, 320, 100, 100, 0.95, 5), (100, 100, 40, 40, 0.10, 2)])
    dets = postprocess(pred, 10, 0.5, 0.5, 1.0, (0, 0), (640, 640))
    assert len(dets) == 1
    assert dets[0].label == 5
    assert dets[0].score == pytest.approx(0.855, rel=1e-3)
    x1, y1, x2, y2 = dets[0].box
    assert x2 - x1 == pytest.approx(100, abs=1)
    assert y2 - y1 == pytest.approx(100, abs=1)


def test_postprocess_v8_layout():
    pred = np.zeros((1, 2, 4 + 10), dtype=np.float32)
    pred[0, 0, :4] = [320, 320, 50, 50]
    pred[0, 0, 4 + 3] = 0.88
    dets = postprocess(pred, 10, 0.5, 0.5, 1.0, (0, 0), (640, 640))
    assert len(dets) == 1
    assert dets[0].label == 3
    assert dets[0].score == pytest.approx(0.88, rel=1e-3)


def test_postprocess_keeps_different_classes():
    pred = _pred_v5(10, [
        (320, 320, 100, 100, 0.9, 0),
        (325, 325, 100, 100, 0.9, 1),
    ])
    dets = postprocess(pred, 10, 0.5, 0.5, 1.0, (0, 0), (640, 640))
    assert len(dets) == 2


def test_postprocess_below_threshold_returns_empty():
    pred = _pred_v5(10, [(320, 320, 100, 100, 0.30, 1)])
    assert postprocess(pred, 10, 0.75, 0.5, 1.0, (0, 0), (640, 640)) == []


def test_postprocess_bad_shape_raises():
    with pytest.raises(ValueError):
        postprocess(np.zeros((1, 5, 7), dtype=np.float32), 10, 0.5, 0.5, 1.0, (0, 0), (640, 640))
