# TensorRT 部署笔记

## 1. 为什么不用 C++ 版 tensorrtx 了

比赛时的路径是：`best.pt --gen_wts.py--> yolov5s.wts --(tensorrtx C++)--> yolov5s.engine`，
再在 Python 里用 `ctypes` 加载 `libmyplugins.so`、用 pycuda 跑 engine。

当时能用，但有三个问题，所以本仓库改走 `ONNX → trtexec → engine`：

* `yololayer.h` 里的 `CLASS_NUM`、输入分辨率是**编译期常量**，换个类别数就要重编译；
* 生成的 engine 里含自定义插件，`libmyplugins.so` 必须与 engine 配套，换机容易崩；
* 引擎与 TensorRT / CUDA 版本强绑定，队友换 JetPack 后必须重新编译整个 C++ 工程。

现在的路径只需两步，且 ONNX 是标准中间格式，任何人拿到都能转换。

## 2. 转换

```bash
# 1) 在训练环境导出 ONNX（opset 12，simplify）
python tools/export_onnx.py --weights models/best.pt --out models/yolov5s_orchard.onnx

# 2) 在 Jetson 上转 engine
sudo nvpmodel -m 0 && sudo jetson_clocks
python tools/build_engine.py --onnx models/yolov5s_orchard.onnx --fp16
```

等价的直接命令：

```bash
trtexec --onnx=yolov5s_orchard.onnx \
        --saveEngine=yolov5s_orchard.engine \
        --fp16 --workspace=2048
```

## 3. FP16 还是 INT8

| | FP16 | INT8 |
|---|---|---|
| 精度损失 | 基本无损 | 需要校准，小目标（远处果实）掉点明显 |
| 速度 | 快 | 更快（Jetson 上约 1.5~2×） |
| 成本 | 一条命令 | 需要 ~500 张校准图 + 逐层量化检查 |

结论：**先上 FP16**。比赛任务里"漏检一个远处果实"的代价比"多 5 ms"大得多；
若确实要 INT8，用 `trtexec --int8 --calib=<calibration cache>` 或者
`polygraphy` 做逐层敏感度分析，并重新跑一遍 `tools/eval.py` 对比 mAP。

## 4. 引擎不能跨机器复用

engine 里固化了：

* TensorRT 版本、CUDA 版本
* GPU 架构（sm_72 / sm_87 …）、显存规划
* 输入 shape 与 plugin 集合

所以：

* **不要**把 `.engine` 提交进 git（本仓库已 gitignore），放 GitHub Releases；
* 换 Jetson 型号、升级 JetPack 后必须重新 `build_engine.py`；
* README 里给出 engine 的生成命令，比给出 engine 文件更有价值。

## 5. 常见报错

| 现象 | 原因 | 处理 |
|---|---|---|
| `deserialize_cuda_engine` 返回 `None` | 版本/架构不匹配 | 本机重转 |
| `no kernel image is available` | 引擎为别的 GPU 架构编译 | 本机重转 |
| 输出 shape 不是 `(1, 25200, 15)` | 类别数（10）不符或导出了别的版本 | 检查 `data/labels.txt` 首行与 `--nc` |
| 框整体偏移 | letterbox 的 pad 没还原 | 用 `tests/test_postprocess.py::test_scale_boxes_roundtrip_with_letterbox` 对拍 |
| 延迟忽高忽低 | 未锁频 | `nvpmodel -m 0 && jetson_clocks`，跑 `tools/benchmark.py` |

## 6. 进一步压延迟

* 输入降到 320 或 416（`--imgsz`），对 320×240 相机源几乎无损；
* 用 `trtexec --best` 对比不同 tactic；
* 把 letterbox 改成整图 resize（相机固定 4:3，可省一次 pad）；
* 只对 ROI 区域推理（本仓库已在做），推理面积越小越快；
* 多流并发（`execute_async_v2` + 两个 stream）在本项目没收益，因为单相机顺序处理。
