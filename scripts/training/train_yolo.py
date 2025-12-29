#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
YOLO 训练脚本

用于训练目标检测模型（如猪检测）

Usage:
    python scripts/training/train_yolo.py

配置说明:
    1. 修改 data 参数指向你的数据集配置文件 (YAML)
    2. 修改 model 参数选择模型架构
    3. 根据 GPU 显存调整 batch 大小
"""

import warnings
warnings.filterwarnings('ignore')

from pathlib import Path
from ultralytics import YOLO


# ============================================================================
# 配置参数
# ============================================================================

# 数据集配置文件路径 (相对于项目根目录)
DATA_CONFIG = 'configs/yolo/pig_dataset.yaml'  # 修改为你的数据集配置

# 模型配置
MODEL_CONFIG = 'yolov8n.yaml'  # 可选: yolov8n/s/m/l/x, yolo11n/s/m/l/x

# 预训练权重 (可选, 设为 None 则从头训练)
PRETRAINED = 'yolov8n.pt'  # 可选: yolov8n.pt, yolo11n.pt, None

# 训练参数
TRAIN_CONFIG = {
    'imgsz': 640,           # 输入图像尺寸
    'epochs': 100,          # 训练轮数
    'batch': 16,            # 批次大小 (根据显存调整)
    'workers': 8,           # 数据加载线程数
    'device': '0',          # GPU 设备 ('0', '0,1', 'cpu')
    'optimizer': 'SGD',     # 优化器 (SGD, Adam, AdamW)
    'lr0': 0.01,            # 初始学习率
    'patience': 20,         # 早停耐心值
    'close_mosaic': 10,     # 最后N轮关闭Mosaic增强
    'augment': True,        # 是否使用数据增强
    'project': 'runs/train',  # 输出目录
    'name': 'pig_detector',   # 实验名称
    'resume': False,        # 是否断点续训
}


# ============================================================================
# 训练脚本
# ============================================================================

def main():
    # 获取项目根目录
    project_root = Path(__file__).resolve().parent.parent.parent
    
    # 数据配置文件路径
    data_path = project_root / DATA_CONFIG
    
    print("=" * 60)
    print("YOLO Training")
    print("=" * 60)
    print(f"Model: {MODEL_CONFIG}")
    print(f"Pretrained: {PRETRAINED}")
    print(f"Data: {data_path}")
    print("=" * 60)
    
    # 初始化模型
    if PRETRAINED:
        # 使用预训练权重
        model = YOLO(PRETRAINED)
    else:
        # 从配置文件创建模型
        model = YOLO(MODEL_CONFIG)
    
    # 开始训练
    results = model.train(
        data=str(data_path),
        **TRAIN_CONFIG
    )
    
    print("\n" + "=" * 60)
    print("Training Complete!")
    print(f"Results saved to: {results.save_dir}")
    print("=" * 60)
    
    return results


if __name__ == '__main__':
    main()
