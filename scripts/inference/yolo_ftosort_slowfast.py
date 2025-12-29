#!/usr/bin/env python
"""
YOLO + FTO-SORT + SlowFast 集成检测跟踪识别脚本

Pipeline:
1. YOLO: 目标检测 (检测每帧中的猪)
2. FTO-SORT: 多目标跟踪 (针对农场猪优化的跟踪器)
3. SlowFast: 动作识别 (识别每只猪的行为 normal/fight)

Usage:
    python scripts/inference/yolo_ftosort_slowfast.py \
        --video /path/to/video.mp4 \
        --yolo-weights weights/yolo_pig.pt \
        --slowfast-config configs/slowfast/slowfast_r50_pigava_no_base_full.py \
        --slowfast-weights weights/slowfast_best.pth \
        --output output_video.mp4
"""

import argparse
import os
import os.path as osp
import sys
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
import torch
from tqdm import tqdm

# 获取项目根目录并添加到路径
PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(PROJECT_ROOT))
sys.path.insert(0, str(PROJECT_ROOT / "trackers"))

# 从 trackers 导入跟踪器
from boxmot.trackers.ftosort.fto_sort import FTOSORT
from boxmot.trackers.botsort.bot_sort import BoTSORT
from boxmot.trackers.bytetrack.byte_tracker import BYTETracker

# MMAction2 imports
from mmengine.config import Config
from mmengine.registry import init_default_scope
from mmengine.runner import load_checkpoint
from mmengine.structures import InstanceData
from mmaction.registry import MODELS
from mmaction.structures import ActionDataSample


# ============================================================================
# Data Classes
# ============================================================================

@dataclass
class TrackBuffer:
    """存储每个 track 的历史帧信息用于动作识别"""
    track_id: int
    frames: deque = field(default_factory=lambda: deque(maxlen=64))
    bboxes: deque = field(default_factory=lambda: deque(maxlen=64))
    frame_indices: deque = field(default_factory=lambda: deque(maxlen=64))
    last_action: str = "normal"
    last_score: float = 0.0


# ============================================================================
# Arguments
# ============================================================================

def parse_args():
    parser = argparse.ArgumentParser(
        description='YOLO + FTO-SORT + SlowFast 猪行为检测')
    
    # Input/Output
    parser.add_argument('--video', type=str, required=True,
                        help='输入视频路径')
    parser.add_argument('--output', type=str, default='output.mp4',
                        help='输出视频路径')
    parser.add_argument('--output-dir', type=str, default=None,
                        help='输出帧目录 (用于调试)')
    
    # YOLO
    parser.add_argument('--yolo-weights', type=str, 
                        default='/home/BXN/ultralytics/best.pt',
                        help='YOLO 权重路径')
    parser.add_argument('--yolo-conf', type=float, default=0.3,
                        help='YOLO 检测置信度阈值')
    parser.add_argument('--yolo-iou', type=float, default=0.5,
                        help='YOLO NMS IOU 阈值')
    parser.add_argument('--yolo-classes', type=int, nargs='+', default=None,
                        help='YOLO 检测类别 (None=所有类别)')
    
    # ROI 区域检测
    parser.add_argument('--roi', type=str, default=None,
                        help='检测区域 ROI，格式: "x1,y1,x2,y2" (像素) 或 "x1,y1,x2,y2,rel" (比例0-1)')
    parser.add_argument('--roi-mode', type=str, default='center',
                        choices=['center', 'overlap', 'inside'],
                        help='ROI 过滤模式: center(中心点在ROI内), overlap(与ROI有交集), inside(完全在ROI内)')
    parser.add_argument('--roi-interactive', action='store_true',
                        help='交互式选择 ROI 区域')
    
    # FTO-SORT
    parser.add_argument('--tracker', type=str, default='FTOSORT',
                        choices=['FTOSORT', 'BoTSORT', 'BYTETracker'],
                        help='跟踪器类型')
    parser.add_argument('--reid-weights', type=str, 
                        default='/home/BXN/fto-sort/weights/MSMT17/osnet_x0_25_msmt17.pt',
                        help='ReID 权重路径')
    parser.add_argument('--with-reid', action='store_true',
                        help='启用 ReID 特征')
    
    # SlowFast
    parser.add_argument('--slowfast-config', type=str,
                        default='/home/BXN/mmaction2/configs/detection/pigava/slowfast_r50_pigava_no_base_full.py',
                        help='SlowFast 配置文件路径')
    parser.add_argument('--slowfast-weights', type=str,
                        default='/home/BXN/mmaction2/work_dirs/slowfast_r50_pigava_no_base_full/best_mAP_overall_epoch_9.pth',
                        help='SlowFast 权重路径')
    parser.add_argument('--clip-len', type=int, default=32,
                        help='SlowFast 输入帧数')
    parser.add_argument('--frame-interval', type=int, default=2,
                        help='SlowFast 帧间隔')
    parser.add_argument('--action-interval', type=int, default=8,
                        help='动作识别间隔帧数')
    
    # Device
    parser.add_argument('--device', type=str, default='cuda:0',
                        help='推理设备')
    
    # Visualization
    parser.add_argument('--show', action='store_true',
                        help='实时显示结果')
    parser.add_argument('--no-save', action='store_true',
                        help='不保存视频')
    
    return parser.parse_args()


# ============================================================================
# ROI (Region of Interest) Utilities
# ============================================================================

def parse_roi(roi_str: str, img_width: int, img_height: int) -> Tuple[int, int, int, int]:
    """解析 ROI 字符串，返回像素坐标 (x1, y1, x2, y2)"""
    parts = roi_str.split(',')
    if len(parts) == 5 and parts[4].strip().lower() == 'rel':
        # 相对坐标 (0-1)
        x1 = int(float(parts[0]) * img_width)
        y1 = int(float(parts[1]) * img_height)
        x2 = int(float(parts[2]) * img_width)
        y2 = int(float(parts[3]) * img_height)
    else:
        # 像素坐标
        x1, y1, x2, y2 = int(parts[0]), int(parts[1]), int(parts[2]), int(parts[3])
    
    return x1, y1, x2, y2


def select_roi_interactive(video_path: str) -> Optional[Tuple[int, int, int, int]]:
    """交互式选择 ROI 区域"""
    cap = cv2.VideoCapture(video_path)
    ret, frame = cap.read()
    cap.release()
    
    if not ret:
        print("Error: 无法读取视频帧")
        return None
    
    print("\n请在弹出的窗口中用鼠标框选 ROI 区域，然后按 Enter 确认或 C 取消")
    roi = cv2.selectROI("Select ROI - Press Enter to confirm, C to cancel", frame, fromCenter=False, showCrosshair=True)
    cv2.destroyAllWindows()
    
    if roi[2] == 0 or roi[3] == 0:
        print("未选择 ROI，将检测全图")
        return None
    
    x1, y1, w, h = roi
    x2, y2 = x1 + w, y1 + h
    print(f"选择的 ROI: ({x1}, {y1}) - ({x2}, {y2})")
    return (x1, y1, x2, y2)


def filter_detections_by_roi(detections: np.ndarray, roi: Tuple[int, int, int, int], mode: str = 'center') -> np.ndarray:
    """
    根据 ROI 过滤检测结果
    
    Args:
        detections: (N, 6) array of [x1, y1, x2, y2, conf, cls]
        roi: (rx1, ry1, rx2, ry2) ROI 区域
        mode: 过滤模式
            - 'center': 检测框中心点在 ROI 内
            - 'overlap': 检测框与 ROI 有交集
            - 'inside': 检测框完全在 ROI 内
    
    Returns:
        过滤后的检测结果
    """
    if len(detections) == 0:
        return detections
    
    rx1, ry1, rx2, ry2 = roi
    keep = []
    
    for i, det in enumerate(detections):
        x1, y1, x2, y2 = det[:4]
        
        if mode == 'center':
            # 中心点在 ROI 内
            cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
            if rx1 <= cx <= rx2 and ry1 <= cy <= ry2:
                keep.append(i)
        
        elif mode == 'overlap':
            # 与 ROI 有交集
            if not (x2 < rx1 or x1 > rx2 or y2 < ry1 or y1 > ry2):
                keep.append(i)
        
        elif mode == 'inside':
            # 完全在 ROI 内
            if x1 >= rx1 and y1 >= ry1 and x2 <= rx2 and y2 <= ry2:
                keep.append(i)
    
    if len(keep) == 0:
        return np.zeros((0, 6), dtype=np.float32)
    
    return detections[keep]


def draw_roi(frame: np.ndarray, roi: Tuple[int, int, int, int], color=(255, 255, 0), thickness=2) -> np.ndarray:
    """在帧上绘制 ROI 区域"""
    rx1, ry1, rx2, ry2 = roi
    cv2.rectangle(frame, (rx1, ry1), (rx2, ry2), color, thickness)
    cv2.putText(frame, 'ROI', (rx1 + 5, ry1 + 25), cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2)
    return frame


# ============================================================================
# YOLO Detector
# ============================================================================

class YOLODetector:
    """YOLO 目标检测器"""
    
    def __init__(self, weights: str, conf: float = 0.3, iou: float = 0.5,
                 classes: Optional[List[int]] = None, device: str = 'cuda:0'):
        from ultralytics import YOLO
        self.model = YOLO(weights)
        self.model.to(device)
        self.conf = conf
        self.iou = iou
        self.classes = classes
        self.device = device
    
    def detect(self, frame: np.ndarray) -> np.ndarray:
        """检测单帧，返回 (N, 6) array of [x1, y1, x2, y2, score, cls]"""
        results = self.model.predict(
            frame, conf=self.conf, iou=self.iou, classes=self.classes, verbose=False)
        
        if len(results) == 0 or results[0].boxes is None or len(results[0].boxes) == 0:
            return np.zeros((0, 6), dtype=np.float32)
        
        boxes = results[0].boxes
        xyxy = boxes.xyxy.cpu().numpy()
        conf = boxes.conf.cpu().numpy().reshape(-1, 1)
        cls = boxes.cls.cpu().numpy().reshape(-1, 1)
        return np.hstack([xyxy, conf, cls]).astype(np.float32)


# ============================================================================
# SlowFast Recognizer
# ============================================================================

class SlowFastRecognizer:
    """SlowFast 动作识别器 - 使用与 val_pipeline 相同的处理方式"""
    
    def __init__(self, config_path: str, checkpoint_path: str, device: str = 'cuda:0'):
        self.device = device
        self.cfg = Config.fromfile(config_path)
        init_default_scope(self.cfg.get('default_scope', 'mmaction'))
        
        self.model = MODELS.build(self.cfg.model)
        load_checkpoint(self.model, checkpoint_path, map_location='cpu')
        self.model.to(device)
        self.model.eval()
        
        self.label_map = {1: 'normal', 2: 'fight'}
        self.custom_classes = [1, 2]
        self.clip_len = 32
        self.frame_interval = 2
        
    def recognize(self, frames: List[np.ndarray], bboxes: np.ndarray, 
                  img_shape: Tuple[int, int]) -> List[Tuple[str, float]]:
        """识别多个目标的动作 - 使用与 visualize_pigava_det_v2.py 相同的处理"""
        if len(bboxes) == 0:
            return []
        
        h, w = img_shape
        total_needed = self.clip_len * self.frame_interval
        
        # 确保有足够的帧
        frame_list = list(frames)
        if len(frame_list) < total_needed:
            while len(frame_list) < total_needed:
                frame_list = frame_list + frame_list[:min(len(frame_list), total_needed - len(frame_list))]
        
        # 均匀采样帧（模拟 SampleAVAFrames 的 test_mode）
        indices = list(range(0, min(len(frame_list), total_needed), self.frame_interval))[:self.clip_len]
        sampled_frames = [frame_list[i] for i in indices]
        
        # 转 RGB (mmaction2 使用 RGB)
        imgs = []
        for frame in sampled_frames:
            img = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            imgs.append(img)
        
        # Resize: 短边缩放到 256（与 val_pipeline 的 Resize(scale=(-1, 256)) 相同）
        img_h, img_w = imgs[0].shape[:2]
        if img_h < img_w:
            new_h = 256
            new_w = int(img_w * 256 / img_h)
        else:
            new_w = 256
            new_h = int(img_h * 256 / img_w)
        
        resized_imgs = []
        for img in imgs:
            resized = cv2.resize(img, (new_w, new_h), interpolation=cv2.INTER_LINEAR)
            resized_imgs.append(resized)
        
        # Stack: (T, H, W, C)
        imgs_array = np.stack(resized_imgs, axis=0)
        
        # FormatShape: (T, H, W, C) -> (C, T, H, W)
        imgs_tensor = torch.from_numpy(imgs_array).float()
        imgs_tensor = imgs_tensor.permute(3, 0, 1, 2)  # (C, T, H, W)
        
        # 缩放 bboxes：从原始图像像素坐标到 resize 后的像素坐标
        scale_w = new_w / w
        scale_h = new_h / h
        scaled_bboxes = bboxes.copy()
        scaled_bboxes[:, 0::2] *= scale_w  # x1, x2
        scaled_bboxes[:, 1::2] *= scale_h  # y1, y2
        proposals = torch.from_numpy(scaled_bboxes).float()
        
        # 创建 data sample
        datasample = ActionDataSample()
        datasample.proposals = InstanceData(bboxes=proposals)
        datasample.set_metainfo(dict(img_shape=(new_h, new_w)))
        
        # 准备 batch
        batch_data = dict(
            inputs=[imgs_tensor],
            data_samples=[datasample]
        )
        
        with torch.no_grad():
            batch_data = self.model.data_preprocessor(batch_data, training=False)
            result = self.model(**batch_data, mode='predict')
            scores = result[0].pred_instances.scores.cpu().numpy()
        
        # 调试：打印原始分数
        if not hasattr(self, '_debug_count'):
            self._debug_count = 0
        if self._debug_count < 5:
            print(f"\n[DEBUG] scores shape: {scores.shape}, img: {new_h}x{new_w}")
            for i in range(min(3, len(bboxes))):
                print(f"  bbox {i}: scores = {scores[i]}")
            self._debug_count += 1
        
        # 解析结果
        results = []
        for i in range(len(bboxes)):
            if scores.shape[1] == 3:  # 有背景类: [bg, normal, fight]
                normal_score = scores[i, 1]
                fight_score = scores[i, 2]
                if fight_score > normal_score:
                    top_cls = 2
                    top_score = fight_score
                else:
                    top_cls = 1
                    top_score = normal_score
            else:  # 无背景类: [normal, fight]
                normal_score = scores[i, 0]
                fight_score = scores[i, 1]
                if fight_score > normal_score:
                    top_cls = 2
                    top_score = fight_score
                else:
                    top_cls = 1
                    top_score = normal_score
            
            action_name = self.label_map.get(top_cls, f'cls_{top_cls}')
            results.append((action_name, float(top_score)))
        
        return results


# ============================================================================
# Visualization
# ============================================================================

def draw_results(frame: np.ndarray, tracks: np.ndarray, actions: Dict[int, Tuple[str, float]]) -> np.ndarray:
    """绘制检测、跟踪、识别结果
    
    Args:
        tracks: (M, 8) = [x1, y1, x2, y2, track_id, conf, cls, det_idx]
    """
    vis_frame = frame.copy()
    colors = {'normal': (0, 255, 0), 'fight': (0, 0, 255), 'unknown': (128, 128, 128)}
    
    for track in tracks:
        x1, y1, x2, y2, track_id, conf, cls, _ = track
        track_id = int(track_id)
        x1, y1, x2, y2 = int(x1), int(y1), int(x2), int(y2)
        
        action, score = actions.get(track_id, ('unknown', 0.0))
        color = colors.get(action, colors['unknown'])
        
        cv2.rectangle(vis_frame, (x1, y1), (x2, y2), color, 2)
        
        label = f'ID:{track_id} {action}:{score:.2f}'
        (text_w, text_h), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
        cv2.rectangle(vis_frame, (x1, y1 - text_h - 10), (x1 + text_w, y1), color, -1)
        cv2.putText(vis_frame, label, (x1, y1 - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
    
    return vis_frame


# ============================================================================
# Main
# ============================================================================

def main():
    args = parse_args()
    
    print("=" * 60)
    print("YOLO + FTO-SORT + SlowFast 猪行为检测系统")
    print("=" * 60)
    
    # 1. 初始化 YOLO
    print(f"\n[1/3] 加载 YOLO: {args.yolo_weights}")
    detector = YOLODetector(args.yolo_weights, args.yolo_conf, args.yolo_iou, args.yolo_classes, args.device)
    
    # 2. 初始化 FTO-SORT
    print(f"[2/3] 初始化跟踪器: {args.tracker}")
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
    
    # 3. 初始化 SlowFast
    print(f"[3/3] 加载 SlowFast: {args.slowfast_weights}")
    recognizer = SlowFastRecognizer(args.slowfast_config, args.slowfast_weights, args.device)
    
    # 打开视频
    print(f"\n处理视频: {args.video}")
    
    # 4. 设置 ROI (如果指定)
    cap = cv2.VideoCapture(args.video)
    if not cap.isOpened():
        print(f"Error: 无法打开视频 {args.video}")
        return
    
    fps = cap.get(cv2.CAP_PROP_FPS)
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    print(f"视频信息: {width}x{height} @ {fps:.1f}fps, 共 {total_frames} 帧")
    
    # 设置 ROI
    roi = None
    if args.roi_interactive:
        cap.release()
        roi = select_roi_interactive(args.video)
        cap = cv2.VideoCapture(args.video)
    elif args.roi:
        roi = parse_roi(args.roi, width, height)
    
    if roi:
        print(f"ROI 区域: ({roi[0]}, {roi[1]}) - ({roi[2]}, {roi[3]}), 模式: {args.roi_mode}")
    
    # 初始化输出
    writer = None
    if not args.no_save:
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        writer = cv2.VideoWriter(args.output, fourcc, fps, (width, height))
        print(f"输出视频: {args.output}")
    
    if args.output_dir:
        os.makedirs(args.output_dir, exist_ok=True)
    
    # Buffers
    track_buffers: Dict[int, TrackBuffer] = {}
    frame_buffer: deque = deque(maxlen=args.clip_len * args.frame_interval)
    actions: Dict[int, Tuple[str, float]] = {}
    
    # 统计每只猪的打架时长
    fight_stats: Dict[int, Dict] = {}  # {track_id: {'fight_frames': int, 'total_frames': int, 'fight_segments': []}}
    current_fight_start: Dict[int, int] = {}  # {track_id: start_frame}
    
    # 处理视频
    frame_id = 0
    pbar = tqdm(total=total_frames, desc="Processing")
    
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        
        frame_id += 1
        frame_buffer.append(frame.copy())
        
        # 1. YOLO 检测 (返回 N x 6: [x1, y1, x2, y2, conf, cls])
        detections = detector.detect(frame)
        
        # 1.5 ROI 过滤
        if roi is not None and len(detections) > 0:
            detections = filter_detections_by_roi(detections, roi, args.roi_mode)
        
        # 2. FTO-SORT 跟踪 (返回 M x 8: [x1, y1, x2, y2, track_id, conf, cls, det_idx])
        if len(detections) > 0:
            tracks = tracker.update(detections, frame)
        else:
            tracks = tracker.update(np.empty((0, 6)), frame)
        
        # 确保 tracks 是 numpy array
        if not isinstance(tracks, np.ndarray):
            tracks = np.array(tracks)
        
        # 3. 更新 track buffers
        for track in tracks:
            x1, y1, x2, y2, track_id, conf, cls, _ = track
            tid = int(track_id)
            if tid not in track_buffers:
                track_buffers[tid] = TrackBuffer(track_id=tid)
            buffer = track_buffers[tid]
            buffer.frames.append(frame.copy())
            buffer.bboxes.append(np.array([x1, y1, x2, y2]))
            buffer.frame_indices.append(frame_id)
        
        # 4. 动作识别
        if frame_id % args.action_interval == 0 and len(tracks) > 0:
            current_bboxes, track_ids = [], []
            for track in tracks:
                x1, y1, x2, y2, track_id, conf, cls, _ = track
                tid = int(track_id)
                buffer = track_buffers.get(tid)
                if buffer and len(buffer.frames) >= 16:
                    current_bboxes.append([x1, y1, x2, y2])
                    track_ids.append(tid)
            
            if current_bboxes:
                results = recognizer.recognize(list(frame_buffer), np.array(current_bboxes), (height, width))
                for tid, (action, score) in zip(track_ids, results):
                    actions[tid] = (action, score)
                    if tid in track_buffers:
                        track_buffers[tid].last_action = action
                        track_buffers[tid].last_score = score
                    
                    # 更新打架统计
                    if tid not in fight_stats:
                        fight_stats[tid] = {'fight_frames': 0, 'total_frames': 0, 'fight_segments': []}
                    
                    fight_stats[tid]['total_frames'] += args.action_interval
                    
                    if action == 'fight':
                        fight_stats[tid]['fight_frames'] += args.action_interval
                        # 开始新的打架片段
                        if tid not in current_fight_start:
                            current_fight_start[tid] = frame_id
                    else:
                        # 结束打架片段
                        if tid in current_fight_start:
                            start = current_fight_start[tid]
                            fight_stats[tid]['fight_segments'].append((start, frame_id))
                            del current_fight_start[tid]
        
        # 5. 使用缓存的动作结果绘制
        current_actions = {}
        for track in tracks:
            tid = int(track[4])  # track_id is at index 4
            if tid in actions:
                current_actions[tid] = actions[tid]
            elif tid in track_buffers:
                current_actions[tid] = (track_buffers[tid].last_action, track_buffers[tid].last_score)
        
        vis_frame = draw_results(frame, tracks, current_actions)
        
        # 绘制 ROI
        if roi is not None:
            draw_roi(vis_frame, roi)
        
        cv2.putText(vis_frame, f'Frame: {frame_id}/{total_frames}', (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)
        cv2.putText(vis_frame, f'Tracks: {len(tracks)}', (10, 65), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)
        cv2.putText(vis_frame, f'Tracker: {args.tracker}', (10, 100), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 0), 2)
        if roi is not None:
            cv2.putText(vis_frame, f'ROI: {args.roi_mode}', (10, 135), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 0), 2)
        
        if writer:
            writer.write(vis_frame)
        if args.output_dir:
            cv2.imwrite(osp.join(args.output_dir, f'{frame_id:06d}.jpg'), vis_frame)
        if args.show:
            cv2.imshow('YOLO + FTO-SORT + SlowFast', vis_frame)
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break
        
        pbar.update(1)
    
    pbar.close()
    cap.release()
    if writer:
        writer.release()
    cv2.destroyAllWindows()
    
    # 结束未关闭的打架片段
    for tid in current_fight_start:
        start = current_fight_start[tid]
        if tid in fight_stats:
            fight_stats[tid]['fight_segments'].append((start, frame_id))
    
    print(f"\n处理完成! 共处理 {frame_id} 帧")
    if not args.no_save:
        print(f"输出保存至: {args.output}")
    
    # 输出打架统计
    print("\n" + "=" * 60)
    print("打架时长统计 (Fight Duration Statistics)")
    print("=" * 60)
    
    if not fight_stats:
        print("未检测到任何目标")
    else:
        # 按打架时长排序
        sorted_stats = sorted(fight_stats.items(), 
                              key=lambda x: x[1]['fight_frames'], reverse=True)
        
        for tid, stats in sorted_stats:
            fight_frames = stats['fight_frames']
            total_frames = stats['total_frames']
            fight_seconds = fight_frames / fps
            total_seconds = total_frames / fps
            fight_ratio = fight_frames / total_frames * 100 if total_frames > 0 else 0
            
            print(f"\n猪 ID: {tid}")
            print(f"  打架时长: {fight_seconds:.1f} 秒 ({fight_frames} 帧)")
            print(f"  总跟踪时长: {total_seconds:.1f} 秒 ({total_frames} 帧)")
            print(f"  打架占比: {fight_ratio:.1f}%")
            
            if stats['fight_segments']:
                print(f"  打架片段:")
                for i, (start, end) in enumerate(stats['fight_segments'], 1):
                    start_sec = start / fps
                    end_sec = end / fps
                    duration = (end - start) / fps
                    print(f"    [{i}] {start_sec:.1f}s - {end_sec:.1f}s (时长: {duration:.1f}s)")
        
        # 总体统计
        total_fight_frames = sum(s['fight_frames'] for s in fight_stats.values())
        total_fight_seconds = total_fight_frames / fps
        print(f"\n总打架时长: {total_fight_seconds:.1f} 秒")
        print(f"涉及打架的猪数量: {sum(1 for s in fight_stats.values() if s['fight_frames'] > 0)}")
    
    print("=" * 60)


if __name__ == '__main__':
    main()

