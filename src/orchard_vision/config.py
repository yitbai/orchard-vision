# -*- coding: utf-8 -*-
"""配置加载。

设计目标：把原来硬编码在 ``params.py`` 里的 ``/home/jetson/rc2024/...``
绝对路径全部换成"相对仓库根目录 + 可用环境变量覆盖"，让代码在任何机器
上都能 clone 下来直接跑。
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import yaml

#: 仓库根目录（src/orchard_vision/config.py -> 上三级）
REPO_ROOT = Path(__file__).resolve().parents[2]


def _as_path(value, root: Path) -> Optional[Path]:
    if value in (None, ""):
        return None
    p = Path(str(value)).expanduser()
    return p if p.is_absolute() else (root / p).resolve()


@dataclass
class ModelConfig:
    labels: Path
    engine: Optional[Path] = None
    onnx: Optional[Path] = None
    input_size: int = 640
    conf_thres: float = 0.75
    iou_thres: float = 0.50


@dataclass
class CameraConfig:
    source: object = 0
    width: int = 320
    height: int = 240


@dataclass
class Config:
    root: Path
    model: ModelConfig
    camera: CameraConfig = field(default_factory=CameraConfig)
    roi: Dict[str, List[Tuple[int, int, int, int]]] = field(default_factory=dict)
    raw: dict = field(default_factory=dict)

    # ---------------------------------------------------------------
    def labels(self) -> List[str]:
        """读取 ``model.labels`` 指向的类别名文件（首行为类别数）。"""
        return load_labels(self.model.labels)

    def weights(self) -> Path:
        """按 engine -> onnx 的优先级返回可用的权重文件。"""
        for p in (self.model.engine, self.model.onnx):
            if p is not None and Path(p).is_file():
                return Path(p)
        raise FileNotFoundError(
            "未找到权重文件。请先运行 tools/export_onnx.py 或 tools/build_engine.py，"
            "或从 GitHub Releases 下载到 models/ 目录（见 models/README.md）。"
        )


def load_labels(path) -> List[str]:
    """读取类别名文件，首行为类别数。

    Raises:
        ValueError: 文件首行的数量与实际行数不一致。
    """
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError("类别名文件不存在: {}".format(path))
    with open(path, encoding="utf-8") as f:
        lines = [line.strip() for line in f.read().splitlines()]
    lines = [line for line in lines if line]
    if not lines:
        raise ValueError("类别名文件为空: {}".format(path))
    declared = int(lines[0])
    names = lines[1:]
    if declared != len(names):
        raise ValueError(
            "类别名文件首行声明 {} 类，实际 {} 类: {}".format(declared, len(names), path)
        )
    return names


def load_config(path=None) -> Config:
    """加载 YAML 配置。

    Args:
        path: 配置文件路径。缺省依次尝试环境变量 ``ORCHARD_CONFIG``、
            ``configs/default.yaml``。

    Returns:
        Config 实例。
    """
    root = Path(os.environ.get("ORCHARD_ROOT", REPO_ROOT)).expanduser().resolve()
    if path is None:
        path = os.environ.get("ORCHARD_CONFIG", root / "configs" / "default.yaml")
    path = Path(path)

    with open(path, encoding="utf-8") as f:
        raw = yaml.safe_load(f) or {}

    m = raw.get("model", {})
    model = ModelConfig(
        labels=_as_path(m.get("labels", "data/labels.txt"), root),
        engine=_as_path(m.get("engine"), root),
        onnx=_as_path(m.get("onnx"), root),
        input_size=int(m.get("input_size", 640)),
        conf_thres=float(m.get("conf_thres", 0.75)),
        iou_thres=float(m.get("iou_thres", 0.50)),
    )

    c = raw.get("camera", {})
    camera = CameraConfig(
        source=c.get("source", 0),
        width=int(c.get("width", 320)),
        height=int(c.get("height", 240)),
    )

    roi = {
        name: [tuple(int(v) for v in rect) for rect in rects]
        for name, rects in (raw.get("roi") or {}).items()
    }

    return Config(root=root, model=model, camera=camera, roi=roi, raw=raw)
