# 权重文件

大文件不入库。本目录只放"下载/生成方式"，`.gitignore` 已忽略：

```
models/*.pt  models/*.onnx  models/*.engine  models/*.wts
```

## 获取方式

### A. 从 Releases 下载（推荐）

[v1.0.0](https://github.com/yitbai/orchard-vision/releases/tag/v1.0.0) 提供两个文件：

| 文件 | 大小 | 用途 | SHA-256 |
|---|---:|---|---|
| `yolov5s_orchard.onnx` | 28.6 MB | 任意平台（ONNX Runtime） | `4d9acc5b54e33292307ebb48b6f85b1cc013c5723491633e21a251c5bc15b8e7` |
| `yolov5s_orchard.pt` | 14.4 MB | 原始 checkpoint，用于继续训练/重新导出 | `0f8850f6bb3278d9ac79c23e0846a0071e6721416cbe0552f5fccb3383a6637b` |

下载后放进本目录，或改 `configs/default.yaml` 里的 `model.onnx` 路径。

**没有提供 `.engine`**：TensorRT 引擎与 JetPack / TensorRT 版本、GPU 架构强绑定，
在别的机器上打开会直接 `deserialize` 失败。请按 B 在本机重新生成。

### B. 自己从 `.pt` 生成 ONNX / engine

```bash
pip install ultralytics
python tools/export_onnx.py --weights models/yolov5s_orchard.pt --out models/yolov5s_orchard.onnx
python tools/build_engine.py --onnx models/yolov5s_orchard.onnx --fp16
```

### C. 自己训练

见 README §7。数据不在仓库里，需要先按 `data/README.md` 重建。

## 校验

下载后建议校验一下，避免"文件名对、内容错"的经典事故：

```bash
sha256sum models/yolov5s_orchard.onnx
```

把结果写进 Release 说明。发布时请在 Release 里注明：

* 训练数据版本 / 类别数（10）
* 输入分辨率（640）
* mAP（来自 `results/eval.md`，不要手填）
* engine 对应的 JetPack 与 TensorRT 版本
