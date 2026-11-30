# Orchard Vision · 智慧果园采摘机器人视觉识别模块

> 2025 睿抗机器人开发者大赛（RAICOM）CAIR 工程竞技 · 智慧果园赛项 —— 视觉子系统
> YOLOv5s + TensorRT · Jetson 边缘部署 · 10 类果实/路标 · 多进程共享内存分发

![Python](https://img.shields.io/badge/Python-3.8%2B-3776AB?logo=python&logoColor=white)
![YOLOv5](https://img.shields.io/badge/Model-YOLOv5s-00BFFF)
![TensorRT](https://img.shields.io/badge/Deploy-TensorRT%20FP16-76B900?logo=nvidia&logoColor=white)
![License](https://img.shields.io/badge/License-MIT-green)
[![CI](https://github.com/yitbai/orchard-vision/actions/workflows/ci.yml/badge.svg)](https://github.com/yitbai/orchard-vision/actions/workflows/ci.yml)

![标注样例](assets/samples/labels_preview.jpg)

*数据集样例：单帧 10 类目标（4 种果实 + 2 种成熟度 + 路标/路口编号），框为人工标注。*

---

## 1. 这个仓库是什么

一台自主采摘机器人要在一张"果园地图"上完成 **巡线 → 找到果树 → 判断果实成熟度 →
机械臂抓取 → 按种类分别投放到不同仓位** 的全流程。本仓库是其中的**视觉识别模块**：

| 能力 | 实现 |
|---|---|
| 检测什么 | 10 类：坏/生/熟 柠檬与樱桃（6 类）、车道尽头、3 个 T 字路口编号 |
| 跑在哪 | NVIDIA Jetson（JetPack + TensorRT），320×240 双相机输入 |
| 多快 | 单帧推理 + 后处理见 [§6 结果](#6-结果)，端到端流水线 `apps/pipeline_demo.py` |
| 输出给谁 | 任务状态机：通过 **256 字节定长帧协议** 把类别 + 包围框交给控制进程 |

> **边界说明**：本仓库只包含视觉部分。机械臂逆解、底盘运动学、ROS 节点、
> 循线与 AprilTag 定位属于队伍软件栈的其他模块，未包含在内；
> 它们与视觉模块的接口见 [`docs/robot-integration.md`](docs/robot-integration.md)。

## 2. 为什么不是"跑个 YOLO 就完事"

比赛现场的问题不在模型本身，而在**工程化**：

* **误检会直接打乱任务状态机** —— 夹爪里已经抓住的果实会被重复识别成"待抓目标"。
  解决：按任务阶段切换 **ROI 蒙版**，把夹爪/托盘区域整体置黑（见下图）。
* **检测结果要给另一个进程用** —— 视觉进程和控制进程分离（摄像头驱动、
  TensorRT context、机械臂串口都要求独立进程）。跨进程通信如果走队列/pickle，
  会引入额外拷贝和延迟抖动。解决：定长共享内存 + `#` 帧头 sequence lock。
* **换机位就失效** —— 原本 ROI、内参都是对着某台车量出来的硬编码像素值。
  解决：ROI 写进 YAML，按参考画幅自动缩放。

| 原始画面 | 套用 ROI 后（夹爪区域被屏蔽） |
|---|---|
| ![原始](assets/samples/fruit_board.jpg) | ![ROI](assets/samples/roi_mask.jpg) |

## 3. 系统结构

```mermaid
flowchart LR
    A[固定位相机] --> C[(共享内存<br/>帧缓冲)]
    B[机动位相机] --> C
    C --> D[视觉进程<br/>letterbox → TRT → NMS]
    D --> E[ROI 蒙版]
    E --> F[256B 定长检测帧<br/>#id@n@label@x1@y1@x2@y2@*]
    F --> G[任务状态机]
    G --> H[底盘运动]
    G --> I[机械臂抓取]
    G --> J[仓位上料]
```

三个设计要点，详细说明见 [`docs/architecture.md`](docs/architecture.md)：

1. **零拷贝帧传递**：采集进程与推理进程共享一块 `H×W×3` 内存，靠帧计数去重。
2. **sequence-lock 写帧**：先写内容（帧头占位 `@`），最后再立 `#`；读方只要看到
   `#` 就知道整帧已写完，不会读到半帧。
3. **定长 + 无序列化**：单个目标 ~30 字节，256 字节缓冲足够 8 个目标；
   超出时从尾部丢弃并重算数量，绝不越界。

## 4. 快速开始

```bash
git clone https://github.com/yitbai/orchard-vision.git
cd orchard-vision
pip install -e ".[dev]"        # 核心依赖：numpy / opencv / pyyaml

# ① 没有权重也能验证链路（假检测器，只测流程不通模型）
python apps/detect_image.py --mock --no-show --out runs/mock.jpg
python apps/pipeline_demo.py --mock --limit 10

# ② 有 ONNX 权重（普通 PC，CPU 也能跑）
python apps/detect_image.py --source assets/samples/fruit_board.jpg --backend onnx

# ③ Jetson 上用 TensorRT
python tools/build_engine.py --onnx models/yolov5s_orchard.onnx --fp16
python apps/detect_image.py --backend trt
```

权重获取方式见 [`models/README.md`](models/README.md)。

## 5. 数据集

10 类，YOLO 格式（`cls cx cy w h`，归一化）。类别定义见
[`data/labels.txt`](data/labels.txt)，训练配置见 [`data/orchard.yaml`](data/orchard.yaml)。

| id | 名称 | 中文 | 说明 |
|---:|---|---|---|
| 0 | rotten_lemon | 坏柠檬 | 表皮霉变，不可采摘 |
| 1 | rotten_cherry | 坏樱桃 | 不可采摘 |
| 2 | immature_lemon | 生柠檬 | 放生果仓 |
| 3 | immature_cherry | 生樱桃 | 放生果仓 |
| 4 | mature_lemon | 熟柠檬 | 放熟果仓 |
| 5 | mature_cherry | 熟樱桃 | 放熟果仓 |
| 6 | end_of_road | 车道尽头 | 触发循线切换 |
| 7 | T_cross_1 | 路口 1 | 任务分支 |
| 8 | T_cross_2 | 路口 2 | 任务分支 |
| 9 | T_cross_3 | 路口 3 | 任务分支 |

数据规模与分布（由脚本生成）：

```bash
python tools/label_stats.py --root ../datasets/orchard --markdown
```

> 原始数据集不随仓库分发（体积 + 比赛素材归属）。`assets/samples/` 里保留了一张
> 带标注的样例图，用于说明标注格式和类别外观。

## 6. 结果

### 检测精度

在测试集上运行：

```bash
python tools/eval.py --weights models/best.pt --data data/orchard.yaml --split test
```

结果写入 `results/eval.md`。**请以实际运行输出为准**，本仓库不预置任何
未复现的数字（`results/` 目前只有说明文件）。

### 推理性能

```bash
sudo nvpmodel -m 0 && sudo jetson_clocks      # 锁频，保证可复现
python tools/benchmark.py --source assets/samples/fruit_board.jpg --backend trt --runs 200
```

输出 `results/bench.md`：平均/P50/P95 延迟与 FPS。

### 端到端流水线

```bash
python apps/pipeline_demo.py --source 0 --backend trt --limit 100
```

会打印收到帧数、平均延迟、以及"帧头校验失败率"（应接近 0，用于验证
sequence lock 在真实并发下没读到半帧）。

## 7. 训练与部署链路

```bash
# 1) 采集（比赛时用两个脚本：手动按键 / 自动定时）
python tools/split_dataset.py --src ../raw_data --dst ../datasets/orchard

# 2) 训练（ultralytics/yolov5，10 类）
yolo detect train data=data/orchard.yaml model=yolov5s.pt imgsz=640 epochs=300 \
     batch=16 project=runs/train name=orchard

# 3) 导出 ONNX
python tools/export_onnx.py --weights models/best.pt --out models/yolov5s_orchard.onnx

# 4) Jetson 上转 TensorRT
python tools/build_engine.py --onnx models/yolov5s_orchard.onnx --engine models/yolov5s_orchard.engine --fp16
```

FP16/INT8 的选择、校准集准备、以及"引擎不能跨机器复用"的坑，见
[`docs/trt-deployment.md`](docs/trt-deployment.md)。

## 8. 目录结构

```
orchard-vision/
├── apps/                    # 可直接运行的入口（单图/视频/流水线）
├── configs/default.yaml     # 权重、阈值、相机、ROI
├── data/                    # 类别表 + 数据集配置 + 数据说明
├── docs/                    # 架构、TRT 部署、整机集成
├── examples/run_full_robot.py   # 整机集成参考（需队伍其他功能包）
├── models/                  # 权重放这里（不入库，见 models/README.md）
├── results/                 # 评测/benchmark 产出（脚本生成）
├── src/orchard_vision/
│   ├── config.py            # 配置与路径解析（无硬编码绝对路径）
│   ├── detector.py          # TRT / ONNX / Mock 三种后端
│   ├── postprocess.py       # letterbox、坐标还原、类别感知 NMS
│   ├── protocol.py          # 256B 定长检测帧编解码
│   ├── pipeline.py          # 共享内存多进程流水线
│   ├── roi.py               # ROI 蒙版
│   └── visualize.py         # 画框
├── tests/                   # 29 个单测（协议/后处理/ROI/配置）
└── tools/                   # 数据统计、划分、训练评测、导出部署、benchmark
```

## 9. 团队与分工

本项目为 **2025 睿抗机器人开发者大赛（RAICOM）智慧果园赛项** 参赛作品，
由团队共同完成。本仓库（视觉识别模块）的实现与整理由 **yitbai** 负责，
包括：检测模型训练与调参、TensorRT 部署、ROI 策略、跨进程检测帧协议、
多进程流水线编排。

<!-- TODO(发布前填写)：队伍名称、其他成员与各自负责的模块（机械臂 / 底盘 /
     循线 / 定位 / 任务状态机），让分工可核对。 -->

## 10. 许可与致谢

* 本仓库代码以 [MIT](LICENSE) 发布，第三方组件的许可见
  [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md)。
* `src/orchard_vision/detector.py`、`postprocess.py` 的思路与部分实现参考了
  [tensorrtx](https://github.com/wang-xinyu/tensorrtx)（MIT），特此致谢。
* 模型训练基于 [ultralytics/yolov5](https://github.com/ultralytics/yolov5)
  （GPL-3.0）。本仓库**不包含**其源码，仅在训练/导出流程中作为依赖使用；
  如你需要二次分发衍生模型或代码，请遵守其许可证。
* 数据集图片为比赛用仿真果实与标牌，不涉及真实果园或个人隐私数据。
