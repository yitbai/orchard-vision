# -*- coding: utf-8 -*-
"""ROI 与配置单测。"""

import numpy as np
import pytest

from orchard_vision.config import REPO_ROOT, load_config, load_labels
from orchard_vision.roi import apply_roi, build_mask, scale_rects

RECT = [(40, 40, 180, 180)]


def test_build_mask_marks_inside_only():
    mask = build_mask((240, 320), RECT)
    assert mask[100, 100]
    assert not mask[10, 10]
    assert mask.sum() == 140 * 140


def test_apply_roi_zeros_outside():
    img = np.full((240, 320, 3), 255, dtype=np.uint8)
    out = apply_roi(img, RECT)
    assert out[100, 100].tolist() == [255, 255, 255]
    assert out[10, 10].tolist() == [0, 0, 0]
    # 不改入参
    assert img[10, 10].tolist() == [255, 255, 255]


def test_rects_scale_with_resolution():
    scaled = scale_rects(RECT, (480, 640))
    assert scaled == [(80, 80, 360, 360)]
    mask = build_mask((480, 640), RECT)
    assert mask[200, 200]
    assert not mask[20, 20]


def test_apply_roi_multiple_rects():
    img = np.full((100, 100, 3), 7, dtype=np.uint8)
    out = apply_roi(img, [(0, 0, 10, 10), (90, 90, 100, 100)], reference=(100, 100))
    assert out[5, 5, 0] == 7
    assert out[95, 95, 0] == 7
    assert out[50, 50, 0] == 0


def test_load_labels():
    names = load_labels(REPO_ROOT / "data" / "labels.txt")
    assert len(names) == 10
    assert names[0] == "rotten_lemon"
    assert names[-1] == "T_cross_3"


def test_load_labels_count_mismatch(tmp_path):
    p = tmp_path / "bad.txt"
    p.write_text("3\na\nb\n", encoding="utf-8")
    with pytest.raises(ValueError):
        load_labels(p)


def test_load_config_defaults():
    cfg = load_config()
    assert cfg.model.input_size == 640
    assert cfg.model.conf_thres == pytest.approx(0.75)
    assert "mobile_left" in cfg.roi
    assert cfg.camera.width == 320
    assert cfg.model.labels.is_file()
