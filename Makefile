.PHONY: help install test lint format demo pipeline onnx engine bench eval clean

help:
	@echo "install   安装为可编辑包（含开发依赖）"
	@echo "test      跑单测"
	@echo "lint      ruff 检查"
	@echo "demo      单图检测（无权重，mock 后端）"
	@echo "pipeline  多进程共享内存流水线 demo（mock 后端）"
	@echo "onnx      从 best.pt 导出 ONNX"
	@echo "engine    在 Jetson 上转 TensorRT 引擎"
	@echo "bench     延迟 benchmark"
	@echo "eval      在测试集上评 mAP"

install:
	pip install -e ".[dev]"

test:
	pytest -q

lint:
	ruff check .

format:
	ruff check --fix .
	ruff format --check .

demo:
	python apps/detect_image.py --mock --no-show --out runs/demo_image.jpg

pipeline:
	python apps/pipeline_demo.py --mock --limit 20

onnx:
	python tools/export_onnx.py --weights models/best.pt --out models/yolov5s_orchard.onnx

engine:
	python tools/build_engine.py --onnx models/yolov5s_orchard.onnx --fp16

bench:
	python tools/benchmark.py --source assets/samples/fruit_board.jpg --backend trt \
		--runs 200 --out results/bench.md

eval:
	python tools/eval.py --weights models/best.pt --data data/orchard.yaml \
		--split test --out results/eval.md

clean:
	rm -rf runs .pytest_cache .ruff_cache **/__pycache__
