#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""整机集成参考实现（需要比赛用的机器人软件栈，仓库不含）。

这个文件保留下来是为了说明"视觉模块在整机里怎么被调度"，它是
``main.py`` 的精简版：同样的共享内存帧缓冲、同样的 8 个进程、同样的
256 字节检测帧协议。**直接运行会失败**，因为下面这些功能包属于队伍的
机器人软件栈，不在本仓库中：

    arm/         六自由度机械臂逆解与舵机控制
    camera/      ROS 图像采集（双目 / 固定位 + 机动位）
    chassis/     底盘运动学与串口驱动
    lane_detection/  循线
    tag_detection/   AprilTag 定位
    task/        任务状态机
    utils/       PID、滤波、几何工具

接口约定与替换方法见 ``docs/robot-integration.md``。
"""

import sys
import time
from multiprocessing import Array, Process, Value
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from orchard_vision.config import load_config  # noqa: E402
from orchard_vision.detector import create_detector  # noqa: E402
from orchard_vision.protocol import FRAME_SIZE, encode_frame  # noqa: E402
from orchard_vision.roi import apply_named_roi  # noqa: E402

ROBOT_PACKAGES = ("arm", "camera", "chassis", "lane_detection", "tag_detection", "task", "utils")


def _import_robot_stack():
    missing = []
    try:
        from arm.arm_control import arm_control  # noqa: F401
        from camera.camera import camera  # noqa: F401
        from chassis.chassis_control import chassis_control  # noqa: F401
        from lane_detection.lane_det import lane_detection  # noqa: F401
        from tag_detection.tag_det import tag_det  # noqa: F401
        from task.task_management import task_management  # noqa: F401
    except ModuleNotFoundError as exc:
        missing.append(exc.name)
    if missing:
        raise SystemExit(
            "缺少机器人软件栈功能包: {}\n"
            "本文件仅作集成参考，见 docs/robot-integration.md。".format(", ".join(missing))
        )


def main() -> int:
    _import_robot_stack()

    from arm.arm_control import arm_control
    from camera.camera import camera
    from chassis.chassis_control import chassis_control
    from lane_detection.lane_det import lane_detection
    from tag_detection.tag_det import tag_det
    from task.task_management import task_management

    cfg = load_config()
    w, h = cfg.camera.width, cfg.camera.height

    # ---- 进程间共享对象 ------------------------------------------------
    flag_task = Value("i", 1)          # 任务总开关
    flag_yolo = Value("i", 0)          # 视觉检测开关
    flag_mask_type = Value("i", 0)     # 0 无 / 1 左视 / 2 正视含爪 / 3 放置无爪
    detect_frame = Array("c", FRAME_SIZE)   # 检测结果（protocol.py）
    cmd_chassis = Array("d", 4)        # [mode, vx, vy, wz]
    arm_target = Array("d", 7)         # [new_flag, s1..s6]
    pose = Array("d", 7)               # [flag, x, y, z, roll, pitch, yaw]
    flag_lane, number_lane = Value("i", 0), Value("i", 1)
    flag_tag = Value("i", 0)
    slow_down, on_position = Value("i", 0), Value("i", 0)

    img_fixed = np.zeros((h, w, 3), np.uint8)    # 实际为 sharedmem.empty(...)
    img_mobile = np.zeros((h, w, 3), np.uint8)

    procs = [
        Process(target=camera, args=(flag_task, img_fixed, flag_lane, cmd_chassis, cfg, False)),
        Process(target=camera, args=(flag_task, img_mobile, flag_lane, cmd_chassis, cfg, False)),
        Process(target=lane_detection, args=(flag_task, img_fixed, flag_lane, number_lane, cmd_chassis)),
        Process(target=tag_det, args=(flag_task, img_fixed, flag_tag, pose)),
        Process(target=chassis_control, args=(flag_task, cmd_chassis, slow_down, on_position)),
        Process(target=arm_control, args=(flag_task, arm_target)),
        Process(target=task_management,
                args=(flag_task, img_fixed, img_mobile, flag_yolo, detect_frame,
                      flag_mask_type, flag_lane, number_lane, flag_tag, pose,
                      cmd_chassis, slow_down, on_position, arm_target)),
    ]

    detector = create_detector(cfg)   # 加载较慢，先于各进程启动
    for p in procs:
        p.start()

    roi_names = {1: "mobile_left", 2: "mobile_grab", 3: "mobile_put"}
    frame_id = 0
    try:
        while flag_task.value:
            if not flag_yolo.value:
                detect_frame[0:1] = b"@"
                time.sleep(0.05)
                continue

            image = np.array(img_mobile, np.uint8)
            roi_name = roi_names.get(flag_mask_type.value)
            if roi_name:
                image = apply_named_roi(image, cfg.roi, roi_name)

            detections = detector.infer(image)
            frame_id += 1
            detect_frame.raw = encode_frame(frame_id, detections)
            detect_frame[0:1] = b"#"      # sequence lock：内容写完再立帧头
    except KeyboardInterrupt:
        pass
    finally:
        flag_task.value = 0
        for p in procs:
            p.join(timeout=3)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
