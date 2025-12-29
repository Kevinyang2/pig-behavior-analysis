#!/usr/bin/env python
"""
直接从视频进行 YOLO 检测 + FTO-SORT 跟踪，生成 MOT 格式的跟踪结果

Usage:
    python scripts/inference/track_video.py \
        --video /path/to/video.mp4 \
        --yolo-weights weights/yolo.pt \
        --output tracking_result.txt
    
    # 带可视化
    python scripts/inference/track_video.py \
        --video /path/to/video.mp4 \
        --yolo-weights weights/yolo.pt \
        --output tracking_result.txt \
        --draw --draw-video output.mp4
    
    # 使用 ROI 区域
    python scripts/inference/track_video.py \
        --video video.mp4 \
        --yolo-weights yolo.pt \
        --roi "0.1,0,1,1,rel" \
        --output result.txt
"""

import argparse
import os
import sys
import cv2
import numpy as np
from pathlib import Path
from tqdm import tqdm
from typing import Tuple, Optional

# 获取项目根目录并添加到路径
PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(PROJECT_ROOT))
sys.path.insert(0, str(PROJECT_ROOT / "trackers"))

from boxmot import FTOSORT, BoTSORT, BYTETracker


def parse_roi(roi_str: str, img_width: int, img_height: int) -> Tuple[int, int, int, int]:
    """
    解析 ROI 字符串为像素坐标
    
    格式: "x1,y1,x2,y2[,rel]"
    - 如果包含 "rel"，则坐标为相对坐标 (0-1)
    - 否则为绝对像素坐标
    
    Returns:
        (x1, y1, x2, y2) 像素坐标
    """
    parts = roi_str.split(',')
    
    if len(parts) == 5 and parts[4].strip().lower() == 'rel':
        # 相对坐标
        x1 = float(parts[0]) * img_width
        y1 = float(parts[1]) * img_height
        x2 = float(parts[2]) * img_width
        y2 = float(parts[3]) * img_height
    elif len(parts) >= 4:
        # 绝对坐标
        x1, y1, x2, y2 = map(float, parts[:4])
    else:
        raise ValueError(f"无效的 ROI 格式: {roi_str}")
    
    return int(x1), int(y1), int(x2), int(y2)


def filter_detections_by_roi(detections: np.ndarray, roi: Tuple[int, int, int, int], mode: str = 'center') -> np.ndarray:
    """
    根据 ROI 过滤检测框
    
    Args:
        detections: (N, 6) [x1, y1, x2, y2, conf, cls]
        roi: (x1, y1, x2, y2) ROI 区域
        mode: 过滤模式
            - 'center': 检测框中心在 ROI 内
            - 'overlap': 检测框与 ROI 有重叠
            - 'inside': 检测框完全在 ROI 内
    
    Returns:
        过滤后的检测框
    """
    if len(detections) == 0:
        return detections
    
    rx1, ry1, rx2, ry2 = roi
    
    if mode == 'center':
        # 检测框中心在 ROI 内
        cx = (detections[:, 0] + detections[:, 2]) / 2
        cy = (detections[:, 1] + detections[:, 3]) / 2
        mask = (cx >= rx1) & (cx <= rx2) & (cy >= ry1) & (cy <= ry2)
    elif mode == 'overlap':
        # 检测框与 ROI 有重叠
        mask = (detections[:, 0] < rx2) & (detections[:, 2] > rx1) & \
               (detections[:, 1] < ry2) & (detections[:, 3] > ry1)
    elif mode == 'inside':
        # 检测框完全在 ROI 内
        mask = (detections[:, 0] >= rx1) & (detections[:, 2] <= rx2) & \
               (detections[:, 1] >= ry1) & (detections[:, 3] <= ry2)
    else:
        raise ValueError(f"未知的 ROI 过滤模式: {mode}")
    
    return detections[mask]


def draw_roi(frame: np.ndarray, roi: Tuple[int, int, int, int], color=(255, 255, 0), thickness=2) -> np.ndarray:
    """绘制 ROI 区域"""
    x1, y1, x2, y2 = roi
    cv2.rectangle(frame, (x1, y1), (x2, y2), color, thickness)
    cv2.putText(frame, 'ROI', (x1 + 5, y1 + 25), cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2)
    return frame


def parse_args():
    parser = argparse.ArgumentParser(description="YOLO + FTO-SORT 视频跟踪")
    
    # 输入输出
    parser.add_argument('--video', type=str, required=True, help='输入视频路径')
    parser.add_argument('--output', type=str, default='tracking_result.txt', help='输出跟踪结果 (MOT格式)')
    
    # YOLO
    parser.add_argument('--yolo-weights', type=str, required=True, help='YOLO 权重路径')
    parser.add_argument('--yolo-conf', type=float, default=0.25, help='YOLO 置信度阈值')
    parser.add_argument('--yolo-iou', type=float, default=0.5, help='YOLO NMS IOU 阈值')
    parser.add_argument('--yolo-classes', type=int, nargs='+', default=None, help='检测类别')
    
    # 跟踪器
    parser.add_argument('--tracker', type=str, default='FTOSORT',
                        choices=['FTOSORT', 'BoTSORT', 'BYTETracker'],
                        help='跟踪器类型')
    parser.add_argument('--reid-weights', type=str, 
                        default='weights/MSMT17/osnet_x0_25_msmt17.pt',
                        help='ReID 权重路径')
    parser.add_argument('--with-reid', action='store_true', help='启用 ReID')
    
    # ROI 区域
    parser.add_argument('--roi', type=str, default=None,
                        help='ROI 区域，格式: "x1,y1,x2,y2[,rel]". 示例: "0.1,0,1,1,rel" 或 "100,0,800,600"')
    parser.add_argument('--roi-mode', type=str, default='center',
                        choices=['center', 'overlap', 'inside'],
                        help='ROI 过滤模式: center(中心在ROI内), overlap(有重叠), inside(完全在内)')
    
    # 可视化
    parser.add_argument('--draw', action='store_true', help='绘制跟踪结果')
    parser.add_argument('--draw-video', type=str, default=None, help='输出可视化视频')
    parser.add_argument('--draw-dir', type=str, default=None, help='输出可视化帧目录')
    
    return parser.parse_args()


def main():
    args = parse_args()
    
    print("=" * 60)
    print("YOLO + FTO-SORT 视频跟踪")
    print("=" * 60)
    
    # 初始化 YOLO
    print(f"\n[1/2] 加载 YOLO: {args.yolo_weights}")
    from ultralytics import YOLO
    detector = YOLO(args.yolo_weights)
    
    # 初始化跟踪器
    print(f"[2/2] 初始化跟踪器: {args.tracker}")
    reid_weights = Path(args.reid_weights) if os.path.exists(args.reid_weights) else None
    
    if args.tracker == 'FTOSORT':
        tracker = FTOSORT(
            reid_weights=reid_weights,
            with_reid=args.with_reid
        )
    elif args.tracker == 'BoTSORT':
        tracker = BoTSORT(
            reid_weights=reid_weights,
            with_reid=args.with_reid
        )
    elif args.tracker == 'BYTETracker':
        tracker = BYTETracker()
    
    # 打开视频
    print(f"\n处理视频: {args.video}")
    cap = cv2.VideoCapture(args.video)
    if not cap.isOpened():
        print(f"Error: 无法打开视频 {args.video}")
        return
    
    fps = cap.get(cv2.CAP_PROP_FPS)
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    print(f"视频信息: {width}x{height} @ {fps:.1f}fps, 共 {total_frames} 帧")
    
    # 解析 ROI
    roi = None
    if args.roi:
        roi = parse_roi(args.roi, width, height)
        print(f"ROI 区域: ({roi[0]}, {roi[1]}) - ({roi[2]}, {roi[3]}), 模式: {args.roi_mode}")
    
    # 初始化输出
    writer = None
    if args.draw and args.draw_video:
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        writer = cv2.VideoWriter(args.draw_video, fourcc, fps, (width, height))
        print(f"输出视频: {args.draw_video}")
    
    if args.draw_dir:
        os.makedirs(args.draw_dir, exist_ok=True)
    
    # 跟踪结果
    all_results = []
    
    # 处理视频
    frame_id = 0
    pbar = tqdm(total=total_frames, desc="Processing")
    
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        
        frame_id += 1
        
        # YOLO 检测
        results = detector.predict(
            frame, 
            conf=args.yolo_conf, 
            iou=args.yolo_iou,
            classes=args.yolo_classes,
            verbose=False
        )
        
        # 转换检测结果: (N, 6) = [x1, y1, x2, y2, conf, cls]
        if len(results) > 0 and results[0].boxes is not None and len(results[0].boxes) > 0:
            boxes = results[0].boxes
            xyxy = boxes.xyxy.cpu().numpy()
            conf = boxes.conf.cpu().numpy().reshape(-1, 1)
            cls = boxes.cls.cpu().numpy().reshape(-1, 1)
            dets = np.hstack([xyxy, conf, cls]).astype(np.float32)
        else:
            dets = np.empty((0, 6), dtype=np.float32)
        
        # ROI 过滤
        if roi is not None and len(dets) > 0:
            dets = filter_detections_by_roi(dets, roi, args.roi_mode)
        
        # 跟踪
        if len(dets) > 0:
            # tracker.update 返回: (M, 8) = [x1, y1, x2, y2, track_id, conf, cls, det_idx]
            tracks = tracker.update(dets, frame)
        else:
            tracks = tracker.update(np.empty((0, 6)), frame)
        
        # 保存跟踪结果 (MOT 格式)
        # frame_id, track_id, x, y, w, h, conf, -1, -1, -1
        for track in tracks:
            x1, y1, x2, y2, track_id, conf, cls, _ = track
            w, h = x2 - x1, y2 - y1
            result = [frame_id, int(track_id), x1, y1, w, h, conf, -1, -1, -1]
            all_results.append(result)
        
        # 可视化
        if args.draw:
            vis_frame = frame.copy()
            
            # 绘制 ROI 区域
            if roi is not None:
                draw_roi(vis_frame, roi)
            
            for track in tracks:
                x1, y1, x2, y2, track_id, conf, cls, _ = track
                # 画框
                cv2.rectangle(vis_frame, (int(x1), int(y1)), (int(x2), int(y2)), (0, 255, 0), 2)
                # 标签
                label = f'ID:{int(track_id)}'
                cv2.putText(vis_frame, label, (int(x1), int(y1) - 10),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
            
            # 帧信息
            cv2.putText(vis_frame, f'Frame: {frame_id}', (10, 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)
            cv2.putText(vis_frame, f'Tracks: {len(tracks)}', (10, 65),
                        cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)
            
            if writer:
                writer.write(vis_frame)
            if args.draw_dir:
                cv2.imwrite(os.path.join(args.draw_dir, f'{frame_id:08d}.jpg'), vis_frame)
        
        pbar.update(1)
    
    pbar.close()
    cap.release()
    if writer:
        writer.release()
    
    # 保存跟踪结果
    print(f"\n保存跟踪结果: {args.output}")
    with open(args.output, 'w') as f:
        for result in all_results:
            line = ','.join(map(str, result))
            f.write(line + '\n')
    
    print(f"\n处理完成!")
    print(f"  总帧数: {frame_id}")
    print(f"  跟踪记录数: {len(all_results)}")
    print(f"  输出文件: {args.output}")


if __name__ == '__main__':
    main()

