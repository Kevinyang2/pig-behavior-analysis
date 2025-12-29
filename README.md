# 🐷 Pig Behavior Analysis

基于深度学习的猪行为分析系统，集成目标检测、多目标跟踪和动作识别功能。

## 📋 功能特性

- **YOLO 目标检测**：基于 YOLOv11/YOLOv8 的猪检测
- **FTO-SORT 多目标跟踪**：针对猪场景优化的跟踪算法，解决遮挡丢失、ID切换等问题
- **SlowFast 动作识别**：基于 MMAction2 的猪行为识别（正常/打架）
- **端到端推理**：集成检测、跟踪、识别的完整 pipeline

## 🏗️ 项目结构

```
pig-behavior-analysis/
├── configs/                    # 配置文件
│   ├── yolo/                   # YOLO 训练配置
│   │   └── tomato.yaml         # 数据集配置示例
│   └── slowfast/               # SlowFast 训练配置
│       └── slowfast_r50_pigava_no_base_full.py
├── scripts/                    # 脚本
│   ├── training/               # 训练脚本
│   │   └── train_yolo.py       # YOLO 训练脚本
│   └── inference/              # 推理脚本
│       ├── yolo_ftosort_slowfast.py  # 完整 pipeline
│       └── track_video.py      # 纯跟踪脚本
├── trackers/                   # 跟踪器模块
│   └── boxmot/                 # FTO-SORT 跟踪器
│       ├── trackers/
│       │   ├── ftosort/        # FTO-SORT 核心（优化版）
│       │   ├── botsort/        # BoT-SORT
│       │   └── bytetrack/      # ByteTrack
│       ├── motion/             # 运动模型（卡尔曼滤波等）
│       ├── appearance/         # ReID 外观模型
│       └── utils/              # 工具函数
├── docs/                       # 文档
│   └── FTO-SORT_改进说明.md    # FTO-SORT 改进详解
├── data/                       # 数据目录
├── weights/                    # 模型权重
├── requirements.txt            # Python 依赖
└── README.md
```

## 🔧 安装

### 1. 创建环境

```bash
conda create -n pig python=3.10
conda activate pig
```

### 2. 安装依赖

```bash
pip install -r requirements.txt
```

### 3. 安装 MMAction2 (动作识别)

```bash
pip install openmim
mim install mmengine mmcv mmdet mmaction2
```

### 4. 下载预训练权重

```bash
# ReID 权重 (可选)
mkdir -p weights
# 从 https://github.com/KaiyangZhou/deep-person-reid 下载
```

## 🚀 快速开始

### 1. YOLO 训练

```bash
python scripts/training/train_yolo.py
```

修改 `configs/yolo/tomato.yaml` 为你的数据集配置：

```yaml
path: /path/to/your/dataset
train: images/train
val: images/val
nc: 1
names: ['pig']
```

### 2. SlowFast 训练

```bash
cd /path/to/mmaction2
python tools/train.py configs/detection/pigava/slowfast_r50_pigava_no_base_full.py
```

### 3. 推理 - 纯跟踪

```bash
python scripts/inference/track_video.py \
    --video /path/to/video.mp4 \
    --yolo-weights /path/to/yolo.pt \
    --output tracking_result.txt \
    --draw --draw-video output.mp4
```

### 4. 推理 - 完整 Pipeline (检测+跟踪+识别)

```bash
python scripts/inference/yolo_ftosort_slowfast.py \
    --video /path/to/video.mp4 \
    --yolo-weights weights/yolo_pig.pt \
    --slowfast-config configs/slowfast/slowfast_r50_pigava_no_base_full.py \
    --slowfast-weights weights/slowfast_best.pth \
    --output output.mp4
```

### 5. 使用 ROI 区域

```bash
# 相对坐标 (0-1)
python scripts/inference/track_video.py \
    --video video.mp4 \
    --yolo-weights yolo.pt \
    --roi "0.1,0,1,1,rel" \
    --output result.txt

# 绝对坐标 (像素)
python scripts/inference/yolo_ftosort_slowfast.py \
    --video video.mp4 \
    --roi "100,0,800,600" \
    --output output.mp4
```

## 📊 FTO-SORT 跟踪器优化

针对猪场景的特殊优化：

| 问题 | 解决方案 |
|-----|---------|
| 遮挡丢失 | 置信度下降检测 + 遮挡状态标记 |
| ID切换 | 遮挡前状态保存 + 优先重连 |
| object_avg被拉低 | 遮挡补偿计算 |
| 死角问题 | 3秒内自动重连 |

详见 [FTO-SORT 改进说明](docs/FTO-SORT_改进说明.md)

## ⚙️ 参数说明

### FTO-SORT 跟踪参数

| 参数 | 默认值 | 说明 |
|-----|--------|------|
| `track_high_thresh` | 0.5 | 高置信度匹配阈值 |
| `track_low_thresh` | 0.1 | 低置信度匹配阈值 |
| `new_track_thresh` | 0.6 | 新建轨迹置信度阈值 |
| `match_thresh` | 0.8 | IoU匹配阈值 |
| `track_buffer` | 90 | 丢失轨迹保留帧数（3秒@30fps）|
| `with_reid` | False | 是否启用 ReID |

### YOLO 检测参数

| 参数 | 默认值 | 说明 |
|-----|--------|------|
| `--yolo-conf` | 0.3 | 置信度阈值 |
| `--yolo-iou` | 0.5 | NMS IOU 阈值 |
| `--yolo-classes` | None | 检测类别 |

## 📁 数据格式

### MOT 格式输出

```
frame_id, track_id, x, y, w, h, conf, -1, -1, -1
```

### AVA 格式 (SlowFast)

```
video_id, timestamp, x1, y1, x2, y2, action_id
```

## 🤝 致谢

- [Ultralytics YOLO](https://github.com/ultralytics/ultralytics)
- [MMAction2](https://github.com/open-mmlab/mmaction2)
- [BoxMOT](https://github.com/mikel-brostrom/yolo_tracking)
- [FTO-SORT](https://github.com/) - 农场目标跟踪优化

## 📝 License

本项目遵循 AGPL-3.0 协议。

---

*Last Updated: 2025-01-28*

