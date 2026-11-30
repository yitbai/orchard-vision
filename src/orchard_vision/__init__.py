"""Orchard Vision —— 智慧果园采摘机器人视觉识别模块。

本包只包含与硬件无关的视觉逻辑：预处理、推理封装、后处理、ROI、
以及"检测结果跨进程分发"的共享内存协议。整机集成方式见
``docs/robot-integration.md``。
"""

from .config import Config, load_config
from .types import Detection, FrameResult

__version__ = "1.0.0"
__author__ = "yitbai"

__all__ = ["Config", "load_config", "Detection", "FrameResult", "__version__"]
