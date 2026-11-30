# 与整机其他模块的接口

视觉模块只做一件事：**帧进 → 检测框出**。下面说明它如何与队伍的其余软件栈对接，
以及如果你想让别人复用，需要满足哪些约定。

## 1. 输入：共享内存帧

采集进程创建一块 `(H, W, 3)` 的 uint8 共享内存，视觉进程按名字 attach：

```python
# 采集侧
shm = sharedmem.empty((h, w, 3), np.uint8)
# 视觉侧
img = np.array(shm, np.uint8)
```

对应 `apps/pipeline_demo.py` 里的 `_capture_worker` / `_infer_worker`
（使用标准库 `multiprocessing.shared_memory`，不依赖第三方 `sharedmem` 包）。

若改用 ROS，等价做法是订阅 `sensor_msgs/Image`，把 `msg.data` 直接
`np.frombuffer(...).reshape(h, w, 3)`，不需要 cv_bridge 转换：

```python
def on_image(msg):
    frame = np.frombuffer(msg.data, dtype=np.uint8).reshape(msg.height, msg.width, -1)
    detections = detector.infer(frame[..., :3])
```

## 2. 输出：256 字节检测帧

```python
detect_frame = Array('c', 256)          # 由主进程创建，两个子进程都能访问
detect_frame.raw = encode_frame(frame_id, detections)   # 内容
detect_frame[0:1] = b"#"                # 最后立帧头
```

读取侧（任务状态机）：

```python
from orchard_vision.protocol import decode_frame

res = decode_frame(detect_frame.raw, ready_only=True)
if res.ready and res.frame_id != last_id:       # 用帧号去重
    last_id = res.frame_id
    for det in res.detections:
        name = labels[det.label]
        cx, cy = det.center
```

字段含义见 [`docs/architecture.md`](../docs/architecture.md#3-检测帧协议256-字节定长sequence-lock)。

C++ 侧读取时注意两点：字符串以 `*` 结尾（不是 `\0`），并且要在
解析前检查首字节是否为 `#`。

## 3. 四个调用点

整机上视觉被调用的四个时机，以及各自使用的 ROI：

| 调用点 | 触发条件 | ROI | 用途 |
|---|---|---|---|
| 树上左视 | 巡线到果树旁 | `mobile_left` | 判断树上还有没有可抓果，没有就跳过 |
| 树下正视 | 车对正果树后 | `mobile_grab` | 输出果实类别 + 包围框，用于机械臂逆解 |
| 抓取确认 | 夹爪闭合后 | `mobile_grab` | 框中心是否落在 `grabbed_range` 内，判断抓稳 |
| 前往放置 | 抓取成功、驶向仓位 | `mobile_put` | 只为避免爪中果实被误检（此时只需要路口标志） |

抓取定位的像素→机械臂坐标换算（`params.py` 里的 `f_x_div_dx`、`D_object_to_camera_*`
等）属于机械臂标定，不在本仓库。若要复用，建议直接换成手眼标定 + `solvePnP`，
比"调比例系数"更稳。

## 4. 依赖清单（接入方需要提供）

| 依赖 | 用途 | 本仓库是否包含 |
|---|---|---|
| `camera` 进程 | 写共享内存帧 | ✗ |
| `arm_control` | 接收角度目标 | ✗ |
| `chassis_control` | 接收速度指令 | ✗ |
| `lane_detection` | 循线 + 减速/到位标志 | ✗ |
| `tag_detection` | AprilTag 位姿，用于对正 | ✗ |
| `task_management` | 读检测帧、驱动状态机 | ✗ |

接口形状见 [`examples/run_full_robot.py`](../examples/run_full_robot.py)，
该文件保留了原 `main.py` 的进程编排，但去掉了硬编码路径与内联魔法数。
