#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""在 Jetson 上用 trtexec 把 ONNX 转成 TensorRT 引擎。

用法::

    python tools/build_engine.py --onnx models/yolov5s_orchard.onnx \\
        --engine models/yolov5s_orchard.engine --fp16

注意：
* ``trtexec`` 随 JetPack 自带（``/usr/src/tensorrt/bin/trtexec``）。
* 引擎与 TensorRT / CUDA 版本强绑定，**换机器或升级 JetPack 必须重新生成**，
  所以不要把 ``.engine`` 提交进 git（见 .gitignore），放到 Releases 里。
* 想进一步压延迟可以用 ``--int8``，但需要校准集，见 docs/trt-deployment.md。
"""

import argparse
import shutil
import subprocess
import sys
from pathlib import Path

DEFAULT_TRTEXEC = "/usr/src/tensorrt/bin/trtexec"


def main() -> int:
    ap = argparse.ArgumentParser(description="构建 TensorRT 引擎")
    ap.add_argument("--onnx", default="models/yolov5s_orchard.onnx")
    ap.add_argument("--engine", default="models/yolov5s_orchard.engine")
    ap.add_argument("--trtexec", default=DEFAULT_TRTEXEC)
    ap.add_argument("--fp16", action="store_true", default=True)
    ap.add_argument("--int8", action="store_true")
    ap.add_argument("--workspace", type=int, default=2048, help="MiB")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    onnx, engine = Path(args.onnx), Path(args.engine)
    if not onnx.is_file():
        print("ONNX 不存在: {}".format(onnx), file=sys.stderr)
        return 2
    trtexec = args.trtexec if Path(args.trtexec).is_file() else shutil.which("trtexec")
    if not trtexec and not args.dry_run:
        print("找不到 trtexec，请用 --trtexec 指定路径", file=sys.stderr)
        return 2

    engine.parent.mkdir(parents=True, exist_ok=True)
    cmd = [str(trtexec), "--onnx={}".format(onnx), "--saveEngine={}".format(engine),
           "--workspace={}".format(args.workspace)]
    cmd.append("--int8" if args.int8 else "--fp16")

    print(" ".join(cmd))
    if args.dry_run:
        return 0

    subprocess.run(cmd, check=True)
    print("已生成: {}  ({:.1f} MB)".format(engine, engine.stat().st_size / 1e6))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
