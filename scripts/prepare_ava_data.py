#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
AVA 格式数据准备脚本

将视频转换为 SlowFast 训练所需的 AVA 格式数据

Usage:
    python scripts/prepare_ava_data.py \
        --video-dir /path/to/videos \
        --output-dir /path/to/pig_AVA \
        --fps 30

数据准备流程:
1. 将视频解码为帧 (img_000001.jpg, img_000002.jpg, ...)
2. 创建标注 CSV 文件 (video_id, timestamp, x1, y1, x2, y2, action_id)
3. 创建 proposals PKL 文件
4. 创建动作标签 pbtxt 文件
"""

import argparse
import csv
import os
import pickle
from pathlib import Path
from typing import Dict, List, Tuple

import cv2
from tqdm import tqdm


def extract_frames(video_path: str, output_dir: str, fps: int = 30) -> int:
    """
    从视频提取帧
    
    Args:
        video_path: 视频路径
        output_dir: 输出目录
        fps: 帧率
    
    Returns:
        提取的帧数
    """
    os.makedirs(output_dir, exist_ok=True)
    
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise ValueError(f"无法打开视频: {video_path}")
    
    video_fps = cap.get(cv2.CAP_PROP_FPS)
    frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    
    # 计算采样间隔
    sample_interval = max(1, int(video_fps / fps))
    
    extracted = 0
    frame_id = 0
    
    pbar = tqdm(total=frame_count, desc=f"Extracting {Path(video_path).stem}")
    
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        
        if frame_id % sample_interval == 0:
            extracted += 1
            frame_path = os.path.join(output_dir, f"img_{extracted:06d}.jpg")
            cv2.imwrite(frame_path, frame)
        
        frame_id += 1
        pbar.update(1)
    
    pbar.close()
    cap.release()
    
    return extracted


def create_label_map(output_path: str, labels: List[str]):
    """
    创建动作标签映射文件 (pbtxt 格式)
    
    Args:
        output_path: 输出路径
        labels: 标签列表
    """
    with open(output_path, 'w') as f:
        for i, label in enumerate(labels, 1):
            f.write(f'item {{\n')
            f.write(f'  name: "{label}"\n')
            f.write(f'  id: {i}\n')
            f.write(f'}}\n\n')


def create_empty_exclude_file(output_path: str):
    """创建空的排除时间戳文件"""
    with open(output_path, 'w') as f:
        pass  # 创建空文件


def create_proposals_pkl(output_path: str, proposals: Dict):
    """
    创建 proposals PKL 文件
    
    Args:
        output_path: 输出路径
        proposals: {video_id,timestamp: [[x1,y1,x2,y2,score], ...]}
    """
    with open(output_path, 'wb') as f:
        pickle.dump(proposals, f)


def create_total_frames_meta(output_path: str, video_frames: Dict[str, int]):
    """
    创建视频总帧数元数据文件
    
    Args:
        output_path: 输出路径
        video_frames: {video_id: total_frames}
    """
    with open(output_path, 'wb') as f:
        pickle.dump(video_frames, f)


def parse_args():
    parser = argparse.ArgumentParser(description='Prepare AVA format data')
    parser.add_argument('--video-dir', type=str, required=True,
                        help='视频目录')
    parser.add_argument('--output-dir', type=str, required=True,
                        help='输出目录 (将创建 pig_AVA 格式)')
    parser.add_argument('--fps', type=int, default=30,
                        help='提取帧率')
    parser.add_argument('--labels', type=str, nargs='+',
                        default=['normal', 'fight'],
                        help='动作标签')
    return parser.parse_args()


def main():
    args = parse_args()
    
    # 创建输出目录结构
    output_dir = Path(args.output_dir)
    frames_dir = output_dir / 'frames'
    anno_dir = output_dir / 'annotations'
    
    frames_dir.mkdir(parents=True, exist_ok=True)
    anno_dir.mkdir(parents=True, exist_ok=True)
    
    print("=" * 60)
    print("AVA 格式数据准备")
    print("=" * 60)
    print(f"视频目录: {args.video_dir}")
    print(f"输出目录: {output_dir}")
    print(f"帧率: {args.fps}")
    print(f"动作标签: {args.labels}")
    print("=" * 60)
    
    # 1. 提取视频帧
    print("\n[1/4] 提取视频帧...")
    video_frames = {}
    video_dir = Path(args.video_dir)
    
    for video_path in sorted(video_dir.glob('*.mp4')):
        video_id = video_path.stem
        video_output_dir = frames_dir / video_id
        
        if video_output_dir.exists() and len(list(video_output_dir.glob('*.jpg'))) > 0:
            print(f"  跳过已存在: {video_id}")
            video_frames[video_id] = len(list(video_output_dir.glob('*.jpg')))
        else:
            frame_count = extract_frames(str(video_path), str(video_output_dir), args.fps)
            video_frames[video_id] = frame_count
    
    # 2. 创建标签映射
    print("\n[2/4] 创建标签映射...")
    label_file = anno_dir / 'ava_action_list_v2.2_for_activitynet_2019.pbtxt'
    create_label_map(str(label_file), args.labels)
    print(f"  保存到: {label_file}")
    
    # 3. 创建排除文件
    print("\n[3/4] 创建排除文件...")
    create_empty_exclude_file(str(anno_dir / 'ava_train_excluded_timestamps_v2.2.csv'))
    create_empty_exclude_file(str(anno_dir / 'ava_val_excluded_timestamps_v2.2.csv'))
    
    # 4. 创建元数据
    print("\n[4/4] 创建元数据...")
    meta_file = anno_dir / 'pigava_total_frames.pkl'
    create_total_frames_meta(str(meta_file), video_frames)
    print(f"  保存到: {meta_file}")
    
    print("\n" + "=" * 60)
    print("数据准备完成!")
    print("=" * 60)
    print(f"\n目录结构:")
    print(f"  {output_dir}/")
    print(f"  ├── frames/           # 视频帧")
    for vid in list(video_frames.keys())[:3]:
        print(f"  │   ├── {vid}/")
    print(f"  │   └── ...")
    print(f"  └── annotations/      # 标注文件")
    print(f"      ├── train.csv     # 需要手动创建")
    print(f"      ├── val.csv       # 需要手动创建")
    print(f"      └── ...")
    print(f"\n下一步:")
    print(f"  1. 创建 train.csv 和 val.csv 标注文件")
    print(f"  2. 创建 proposals PKL 文件")
    print(f"  3. 修改配置文件中的 DATA_ROOT 路径")


if __name__ == '__main__':
    main()

