# 数据集说明

## 目录约定

```plain
datasets/orchard/               # 不随仓库分发
├── images/
│   ├── train/  *.jpg
│   ├── val/    *.jpg
│   └── test/   *.jpg
└── labels/
    ├── train/  *.txt           # 每行: cls cx cy w h（归一化到 0~1）
    ├── val/    *.txt
    └── test/   *.txt
```

`data/orchard.yaml` 里的 `path` 指向这个目录；用 `tools/split_dataset.py` 从原始
采集数据生成。`python tools/label_stats.py --root ../datasets/orchard --markdown`
可以打印各类别数量，直接贴进 README。

## 类别定义

| id | 名称 | 判定依据（现场） |
|---:|---|---|
| 0 | rotten_lemon | 表皮霉变/发黑，不可采摘 |
| 1 | rotten_cherry | 同上 |
| 2 | immature_lemon | 青绿色，硬 |
| 3 | immature_cherry | 深红偏暗、体积小 |
| 4 | mature_lemon | 亮黄色 |
| 5 | mature_cherry | 鲜红、有光泽 |
| 6 | end_of_road | 蓝色左转箭头标牌，触发循线切换/减速 |
| 7–9 | T_cross_1..3 | 白底圈号 1/2/3，对应三个任务分支 |

**关键区分是"成熟度"而不是"种类"** —— 因为它直接决定果实投放到哪个仓位：
生果仓 / 熟果仓 / 剔除。模型只需在一个 320×240 画面里区分 6 类果实，
剩下的 4 类是路标。

## 采集与标注

* 采集：机器人相机在比赛场地实拍，手动按键存图（`tools/` 保留了原采集脚本的思路，
  实际采集脚本依赖相机驱动，未包含）。
* 标注：LabelImg / Labelme 导出 YOLO 格式；`classes.txt` 的顺序必须与
  `data/labels.txt` 一致，否则训练出的类别会错位（原项目里就踩过这个坑）。
* 划分：按**视频段**而不是按帧随机划分，避免同一段连续画面同时出现在
  train 和 val 里造成虚高指标。

## 使用限制

* 图片内容为比赛用仿真果实、打印标牌与场地，不含真实果园或个人数据。
* 数据集不随仓库分发：体积较大，且原始采集素材属于参赛队伍共同产出，
  公开与否需队内同意。
* `assets/samples/` 中的样例图仅用于说明标注格式。
