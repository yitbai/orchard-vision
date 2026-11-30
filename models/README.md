# 权重文件

大文件不入库。本目录只放"下载/生成方式"，`.gitignore` 已忽略：

```
models/*.pt  models/*.onnx  models/*.engine  models/*.wts
```

## 三种获取方式

### A. 从 Releases 下载（推荐给评审/面试官）

1. 打开本仓库的 **Releases** 页面；
2. 下载 `yolov5s_orchard.onnx`（约 24 MB，任意平台可用）；
3. 放到本目录，重命名或改 `configs/default.yaml` 里的 `model.onnx` 路径。

Jetson 用户额外下载 `yolov5s_orchard.engine`（**仅在与训练时相同的
TensorRT / JetPack 版本上可用**，否则请按下面 B 自己转）。

### B. 自己从训练好的 `best.pt` 生成

```bash
pip install ultralytics
python tools/export_onnx.py --weights models/best.pt --out models/yolov5s_orchard.onnx
python tools/build_engine.py --onnx models/yolov5s_orchard.onnx --fp16
```

### C. 自己训练

见 README §7。数据不在仓库里，需要先准备好 `datasets/orchard/`。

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
