# results/

本目录存放**脚本生成**的评测结果，不手写数字。

| 文件 | 生成命令 | 内容 |
|---|---|---|
| `eval.md` | `python tools/eval.py --weights models/best.pt --data data/orchard.yaml --split test --out results/eval.md` | mAP@0.5、mAP@0.5:0.95、每类 AP、P/R |
| `bench.md` | `python tools/benchmark.py --source assets/samples/fruit_board.jpg --backend trt --runs 200 --out results/bench.md` | 平均/P50/P95 延迟、FPS、平台 |
| `pipeline.md` | `python apps/pipeline_demo.py --source 0 --backend trt --limit 200 > results/pipeline.md` | 端到端帧率、帧头校验失败率 |

跑完把对应表格贴进 README 的「结果」一节，或在 README 里直接链接本目录文件。
**没有跑过的项目留空**，不要估算。
