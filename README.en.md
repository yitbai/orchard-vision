# Orchard Vision — fruit & road-sign detection for an autonomous picking robot

> Vision subsystem of our team's entry for the **2025 RAICOM "Smart Orchard"**
> robotics competition. YOLOv5s + TensorRT on Jetson, 10 classes, 320×240 dual cameras.
>
> Team entry. The vision module was carried over and iterated from the team's **2024**
> codebase; this repository is the cleaned-up public version, published after the event.

![Python](https://img.shields.io/badge/Python-3.8%2B-3776AB?logo=python&logoColor=white)
![YOLOv5](https://img.shields.io/badge/Model-YOLOv5s-00BFFF)
![TensorRT](https://img.shields.io/badge/Deploy-TensorRT%20FP16-76B900?logo=nvidia&logoColor=white)
![License](https://img.shields.io/badge/License-MIT-green)

![annotated sample](assets/samples/labels_preview.jpg)

*One frame from the dataset: 4 fruit types × {ripe, unripe, rotten} + road signs, boxes are manual labels.*

The robot has to follow a lane, find a tree, decide whether a fruit is ripe,
pick it with a 6-DoF arm and drop it into the right bin — all within a time limit.
This repository covers **perception only**:

| | |
|---|---|
| **Detects** | 10 classes — rotten/unripe/ripe lemon & cherry, end-of-road sign, 3 junction numbers |
| **Runs on** | NVIDIA Jetson (JetPack + TensorRT), two 320×240 cameras |
| **Published to** | the task state machine, over a **256-byte fixed-size shared-memory frame** |

The interesting part is not "YOLO runs". It is the three things that made it usable
on a real robot:

1. **Phase-aware ROI masks** — once the gripper holds a fruit, that fruit must stop
   being a detection target. Switching a configurable ROI per task phase beats
   retraining a "held" class, and is tunable at the field in 5 minutes.
2. **Lock-free 256-byte detection frame** — vision and control live in separate
   processes; a fixed-size buffer with a `#` sequence-lock head avoids
   pickling/queue latency and lets a C++ reader parse it with `strtok`.
3. **No hardware-specific paths** — every path, threshold and ROI lives in
   `configs/default.yaml`, so a reviewer can `git clone` and run a mock pipeline
   with no weights and no robot.

## Quick start

```bash
pip install -e ".[dev]"

# no weights needed — validates the whole chain with a mock detector
python apps/detect_image.py --mock --no-show --out runs/mock.jpg
python apps/pipeline_demo.py --mock --limit 10

# with weights (ONNX on a laptop, TensorRT on Jetson)
python tools/export_onnx.py --weights models/best.pt
python tools/build_engine.py --onnx models/yolov5s_orchard.onnx --fp16
python apps/detect_image.py --backend trt
```

## Weights & results

Trained weights are on the [v1.0.0 release](https://github.com/yitbai/orchard-vision/releases/tag/v1.0.0)
(`yolov5s_orchard.pt`, `yolov5s_orchard.onnx`) — nothing to retrain to check the numbers:

| | |
|---|---|
| Architecture | YOLOv5s, 213 layers, **7.04 M** parameters, 10 classes |
| Output | `(1, 25200, 15)` |
| `best_fitness` at training end | **0.689** (`0.1·mAP@0.5 + 0.9·mAP@0.5:0.95`, from the checkpoint) |
| Post-process parity | 9/9 boxes **IoU = 1.0000** vs. the reference `non_max_suppression` on the sample image |

The competition dataset was **not retained** (the robot was returned at the end of the
event), so there is deliberately **no mAP or FPS table** here — only what can be
reproduced from the released checkpoint. `data/README.md` documents how to rebuild a
dataset and `data/orchard.yaml` + `tools/eval.py` how to re-measure.

## What is inside

```
apps/      runnable entry points (image / video / multi-process pipeline)
src/       config, detector backends (TRT/ONNX/mock), postprocess, protocol, ROI, pipeline
tools/     dataset split & stats, eval, ONNX export, trtexec wrapper, benchmark
tests/     29 unit tests for protocol, postprocess, ROI, config
docs/      architecture, TensorRT deployment, robot integration
```

See [`docs/architecture.md`](docs/architecture.md) for the process diagram and
the reasoning behind the shared-memory design.

## Scope & licence

This is the **vision module only**; the arm kinematics, chassis driver, lane
following and ROS glue belong to the team's larger stack and are not published
here. Reference integration sketch: [`examples/run_full_robot.py`](examples/run_full_robot.py).

Team project: this repository contains the vision module only.

MIT for this repository. Training uses [ultralytics/yolov5](https://github.com/ultralytics/yolov5)
(GPL-3.0, not vendored). The TensorRT post-processing was inspired by
[tensorrtx](https://github.com/wang-xinyu/tensorrtx) (MIT).

> 中文说明见 [README.md](README.md)。
