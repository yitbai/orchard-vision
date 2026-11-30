# -*- coding: utf-8 -*-
"""protocol.py 单测：定长帧的编解码与半帧丢弃。"""

import pytest

from orchard_vision.protocol import (
    FRAME_SIZE,
    HEAD,
    decode_frame,
    encode_frame,
    encode_pairs,
)
from orchard_vision.types import Detection


def dets(n):
    return [Detection(label=i, score=0.9, box=(10 * i, 20 * i, 30 * i, 40 * i)) for i in range(n)]


def test_encode_is_fixed_length_and_padded():
    raw = encode_frame(7, dets(2))
    assert len(raw) == FRAME_SIZE
    assert raw.startswith(b"#7@2@")
    assert raw.endswith(b"*")
    # 内容之后全部是 * 填充，且帧尾标记可被解析
    body = raw.decode("ascii")
    assert body.count("@") == 2 + 5 * 2
    assert set(body[body.find("*"):]) == {"*"}


def test_roundtrip():
    raw = encode_frame(42, dets(3))
    res = decode_frame(raw)
    assert res.ready is True
    assert res.frame_id == 42
    assert len(res) == 3
    assert res.labels() == [0, 1, 2]
    assert res.detections[1].box == (10.0, 20.0, 30.0, 40.0)


def test_empty_frame():
    res = decode_frame(encode_frame(1, []))
    assert res.ready is True
    assert res.frame_id == 1
    assert len(res) == 0


def test_overflow_drops_tail_and_stays_in_budget():
    raw = encode_frame(3, dets(40))
    assert len(raw) == FRAME_SIZE
    res = decode_frame(raw)
    assert res.ready is True
    assert 0 < len(res) < 40


def test_incomplete_frame_is_rejected():
    raw = bytearray(encode_frame(5, dets(2)))
    raw[0:1] = b"@"          # 写方还没立帧头
    res = decode_frame(raw)
    assert res.ready is False
    assert len(res) == 0


def test_missing_tail_is_rejected():
    raw = encode_frame(6, dets(1)).replace(b"*", b"x")
    assert decode_frame(raw).ready is False


def test_garbage_and_empty_input():
    assert decode_frame(b"").ready is False
    assert decode_frame(b"\x00" * 16).ready is False
    assert decode_frame(b"hello world" + b"*" * 32).ready is False


def test_encode_pairs_helper():
    raw = encode_pairs(9, [(5, (1, 2, 3, 4))])
    res = decode_frame(raw)
    assert res.frame_id == 9
    assert res.detections[0].label == 5
    assert res.detections[0].box == (1.0, 2.0, 3.0, 4.0)


def test_head_constant():
    assert HEAD == b"#".decode()


def test_too_small_buffer_raises():
    with pytest.raises(ValueError):
        encode_frame(1, dets(3), size=4)
