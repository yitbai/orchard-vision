# Orchard Vision · 智慧果园采摘机器人视觉识别模块

> 2025 睿抗机器人开发者大赛（RAICOM）CAIR 工程竞技 · 智慧果园赛项 —— 视觉子系统
> YOLOv5s + TensorRT · Jetson 边缘部署 · 10 类果实/路标 · 多进程共享内存分发
>
> 团队参赛作品。视觉模块基于队伍 **2024 版**代码迭代，本仓库是比赛结束后整理出的公开版本。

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

> **边界说明**：本项目为团队参赛作品，本仓库只包含其中的视觉部分。机械臂逆解、底盘运动学、ROS 节点、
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

> **原始数据集未保留**：比赛结束后设备归还，采集数据没有随项目留存，因此本仓库
> **无法给出数据规模、类别分布与验证集指标**。这里只保留 1 张带标注的样例图
> （`assets/samples/labels_preview.jpg`）和完整的标注规范与重建方法
> （[`data/README.md`](data/README.md)），避免用"估计值"充数。

## 6. 结果

权重随 [Releases · v1.0.0](https://github.com/yitbai/orchard-vision/releases/tag/v1.0.0)
发布（`yolov5s_orchard.pt` / `yolov5s_orchard.onnx`），下面的数字都可以下载后复核。

### 6.1 模型

| 项 | 值 | 来源 |
|---|---|---|
| 结构 | YOLOv5s，213 层 | `best.pt` |
| 参数量 | 7,037,095（7.04 M） | 加载 checkpoint 统计 |
| 类别数 | 10 | checkpoint 内嵌 `names`，与 `data/labels.txt` 一致 |
| 输出张量 | `(1, 25200, 15)` | ONNX 导出 |
| 体积 | `.pt` 14.4 MB / `.onnx` 28.6 MB | —— |
| 训练结束时 `best_fitness` | **0.689** | checkpoint 的 `best_fitness` 字段 |

> YOLOv5 的 fitness = `0.1·mAP@0.5 + 0.9·mAP@0.5:0.95`。原始的 `results.csv`
> 和验证集没有保留，所以**无法反推精确的 mAP50**——这里不填估算值。

### 6.2 单张样例图的真实推理

![推理结果](assets/samples/inference_result.jpg)

把 `assets/samples/fruit_board.jpg` 喂给 `best.onnx`（ONNX Runtime，CPU）的结果：

| 置信度阈值 | 检出 | 相对 10 个人工标注 |
|---|---|---|
| 0.75（部署配置） | 5 | 漏检 `mature_cherry` / `mature_lemon` / `T_cross_1` / `T_cross_3` |
| 0.50 | 9 | 漏检 `T_cross_1`，`T_cross_3` 被判成 `T_cross_2` |

**这是一张图，不是评测**，不能代表整体精度。它的价值在于证明权重可用、
链路正确——letterbox → 推理 → 坐标还原 → 类内 NMS → 画框，
其中后处理与 yolov5 官方 `non_max_suppression` 在样例图上 **9 个框逐框 IoU = 1.0000**
完全一致（见 `tests/test_postprocess.py` 的坐标还原用例）。

### 6.3 为什么没有 mAP / FPS 表

比赛结束后设备已归还、数据集未留存，**无法再复现评测**。要补齐：

```bash
# 1) 按 data/README.md 的标注规范重建 ≥200 张测试集
# 2) 评测
python tools/eval.py --weights models/best.pt --data data/orchard.yaml \
       --split test --out results/eval.md
# 3) 在任意 Jetson 上测延迟（先锁频）
sudo nvpmodel -m 0 && sudo jetson_clocks
python tools/benchmark.py --backend trt --runs 200 --out results/bench.md
```

### 6.4 已知问题

* 部署阈值 `conf_thres = 0.75` 偏保守：样例图上 10 个目标只报 5 个。
  比赛时宁可漏检也不愿误检——误检会让任务状态机去抓一个不存在的果实。
* `T_cross_2` / `T_cross_3` 是同类白底圈号，小样本下容易互判。
* 若重做：输入提到 960、给 T_cross 单独做增广、并加**时序投票**（连续 3 帧一致才上报）。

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

## 9. 许可与致谢

* 本仓库代码以 [MIT](LICENSE) 发布，第三方组件的许可见
  [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md)。
* `src/orchard_vision/detector.py`、`postprocess.py` 的思路与部分实现参考了
  [tensorrtx](https://github.com/wang-xinyu/tensorrtx)（MIT），特此致谢。
* 模型训练基于 [ultralytics/yolov5](https://github.com/ultralytics/yolov5)
  （GPL-3.0）。本仓库**不包含**其源码，仅在训练/导出流程中作为依赖使用；
  如你需要二次分发衍生模型或代码，请遵守其许可证。
* 数据集图片为比赛用仿真果实与标牌，不涉及真实果园或个人隐私数据。
