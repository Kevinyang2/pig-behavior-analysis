#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
SlowFast 动作识别训练脚本

用于训练基于 MMAction2 的猪行为识别模型

Usage:
    # 单卡训练
    python scripts/training/train_slowfast.py
    
    # 多卡训练
    bash tools/dist_train.sh configs/slowfast/slowfast_r50_pigava_no_base_full.py 2

数据准备:
    1. 准备 AVA 格式的数据集:
       - frames/: 视频帧目录
       - annotations/: 标注文件 (train.csv, val.csv, *.pbtxt, *.pkl)
    
    2. 修改配置文件中的路径

详细文档: https://mmaction2.readthedocs.io/
"""

import argparse
import os
import sys
from pathlib import Path


def parse_args():
    parser = argparse.ArgumentParser(description='Train SlowFast action recognition')
    parser.add_argument('--config', type=str, 
                        default='configs/slowfast/slowfast_r50_pigava_no_base_full.py',
                        help='配置文件路径')
    parser.add_argument('--work-dir', type=str, default='work_dirs/slowfast',
                        help='工作目录')
    parser.add_argument('--resume', action='store_true',
                        help='是否断点续训')
    parser.add_argument('--gpu-ids', type=str, default='0',
                        help='GPU IDs (如 "0" 或 "0,1")')
    return parser.parse_args()


def main():
    args = parse_args()
    
    # 获取项目根目录
    project_root = Path(__file__).resolve().parent.parent.parent
    config_path = project_root / args.config
    work_dir = project_root / args.work_dir
    
    print("=" * 60)
    print("SlowFast Training (MMAction2)")
    print("=" * 60)
    print(f"Config: {config_path}")
    print(f"Work Dir: {work_dir}")
    print(f"GPU: {args.gpu_ids}")
    print("=" * 60)
    
    # 检查配置文件
    if not config_path.exists():
        print(f"\n错误: 配置文件不存在: {config_path}")
        print("\n请确保:")
        print("  1. 配置文件路径正确")
        print("  2. 已修改配置文件中的数据集路径")
        return
    
    # 构建训练命令
    os.environ['CUDA_VISIBLE_DEVICES'] = args.gpu_ids
    
    # 使用 MMAction2 的训练脚本
    train_cmd = [
        'python',
        '-m', 'mmaction.tools.train',
        str(config_path),
        '--work-dir', str(work_dir),
    ]
    
    if args.resume:
        train_cmd.append('--resume')
    
    print(f"\n执行命令: {' '.join(train_cmd)}\n")
    
    # 执行训练
    os.system(' '.join(train_cmd))


if __name__ == '__main__':
    # 提示信息
    print("""
╔═══════════════════════════════════════════════════════════════╗
║                    SlowFast 训练指南                          ║
╠═══════════════════════════════════════════════════════════════╣
║                                                               ║
║  推荐使用 MMAction2 原生训练命令:                             ║
║                                                               ║
║  # 单卡训练                                                   ║
║  python -m mim train mmaction2 \\                             ║
║      configs/slowfast/slowfast_r50_pigava_no_base_full.py     ║
║                                                               ║
║  # 多卡训练 (2卡)                                             ║
║  bash tools/dist_train.sh \\                                  ║
║      configs/slowfast/slowfast_r50_pigava_no_base_full.py 2   ║
║                                                               ║
╚═══════════════════════════════════════════════════════════════╝
    """)
    main()

