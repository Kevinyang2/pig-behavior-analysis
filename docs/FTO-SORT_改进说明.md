# FTO-SORT 猪场景优化改进

> 针对猪遮挡、死角等问题的跟踪器优化

---

## 1. 问题描述

在猪场监控场景中，FTO-SORT 原始版本存在以下问题：

| 问题 | 描述 |
|-----|------|
| **遮挡丢失** | 猪被遮挡后置信度下降，跟踪丢失 |
| **ID 切换** | 遮挡结束后无法恢复原 ID，分配新 ID |
| **object_avg 被拉低** | 遮挡时检测数量下降，导致平均值被异常值拉低 |
| **死角问题** | 猪进入摄像头死角后再出现，无法重连 |

---

## 2. 改进方案

### 2.1 置信度下降检测（`STrack.update`）

**文件**: `boxmot/trackers/ftosort/fto_sort.py`

```python
# STrack.__init__ 新增属性
self.conf_history = deque(maxlen=10)  # 置信度历史
self.is_occluded = False              # 是否被遮挡
self.stable_conf = self.conf          # 稳定期置信度

# 遮挡前状态保存（用于重连）
self.pre_occlusion_xyxy = None        # 遮挡前的位置
self.pre_occlusion_feat = None        # 遮挡前的外观特征
self.occlusion_start_frame = 0        # 遮挡开始帧
```

**检测逻辑**（在 `STrack.update` 中）：
```python
# 置信度下降超过 30% 视为遮挡
conf_drop_thresh = 0.3
if new_conf < stable_conf * (1 - conf_drop_thresh):
    is_occluded = True
    # 保存遮挡前状态
    pre_occlusion_xyxy = self.xyxy.copy()
    pre_occlusion_feat = self.smooth_feat.copy()
```

---

### 2.2 遮挡轨迹优先重连（`FTOSORT.update` Step 3.5）

**文件**: `boxmot/trackers/ftosort/fto_sort.py`

在 Step 4（创建新轨迹）之前，新增 Step 3.5：

```python
""" Step 3.5: 优先重连被遮挡的轨迹 """
# 1. 找出所有被遮挡过的 lost 轨迹
occluded_lost = [t for t in lost_stracks 
                 if t.pre_occlusion_xyxy is not None]

# 2. 使用遮挡前位置的中心点距离匹配
for occluded_track in occluded_lost:
    for det in unmatched_detections:
        # 计算中心点距离（归一化）
        center_dist = euclidean_distance(pre_occlusion_center, det_center)
        norm_dist = center_dist / target_size
        
        # 动态阈值：遮挡越久允许距离越大
        max_move_ratio = 2.0 + frames_since_occlusion * 0.1
        
        if norm_dist < max_move_ratio:
            # 恢复原 ID
            occluded_track.re_activate(det, new_id=False)
```

**为什么用中心点距离而不是 IoU？**
- IoU 依赖卡尔曼预测位置，遮挡时预测会漂移
- 中心点距离使用保存的遮挡前位置，更稳定

---

### 2.3 object_avg 遮挡补偿（`BaseTrack.stack_object`）

**文件**: `boxmot/trackers/ftosort/basetrack.py`

```python
@staticmethod
def stack_object(detected_count=0.0, occluded_count=0, count=1.0):
    """
    改进的目标数量统计，基于置信度下降检测遮挡
    """
    # 补偿后的目标数量 = 检测到的 + 被遮挡的
    compensated_count = detected_count + occluded_count
    
    # 使用补偿后的值更新 object_avg
    alpha = min(0.1, 2.0 / count)
    BaseTrack.object_avg = BaseTrack.object_avg * (1 - alpha) + compensated_count * alpha
    
    # 四舍五入
    BaseTrack.object_avg = round(BaseTrack.object_avg)
```

**效果对比**：
```
遮挡情况：10只猪，2只被遮挡（置信度下降）

原方案：detected=8 → object_avg 下降
新方案：detected=8, occluded=2, 补偿后=10 → object_avg 保持稳定
```

---

## 3. 调试信息

运行时会输出以下调试信息：

| 标记 | 说明 |
|-----|------|
| `[CONF_DROP]` | 置信度下降，检测到遮挡 |
| `[CONF_RECOVER]` | 置信度恢复 |
| `[OCCLUSION_DEBUG]` | 遮挡重连过程 |
| `[OCCLUSION_RECOVER]` | 遮挡后重连成功 |
| `[OBJECT_AVG]` | 目标数量统计（每100帧） |
| `[OCCLUSION]` | 遮挡补偿信息 |

**示例输出**：
```
[CONF_DROP] Frame 980: ID 4 置信度下降! 0.85 -> 0.45, 保存遮挡前状态
[OCCLUSION_DEBUG] Frame 1004: 待重连的遮挡轨迹: [4], 未匹配检测数: 1
[OCCLUSION_DEBUG] Frame 1004: 尝试重连 ID 4 (遮挡帧数: 26)
[OCCLUSION_DEBUG]   检测框 0: 中心距离=150px, 归一化=1.25, ✓ 候选
[OCCLUSION_RECOVER] Frame 1004: ★★★ ID 4 遮挡后重连成功! ★★★
```

---

## 4. 文件修改清单

| 文件 | 修改内容 |
|-----|---------|
| `boxmot/trackers/ftosort/basetrack.py` | `stack_object` 遮挡补偿、新增类变量 |
| `boxmot/trackers/ftosort/fto_sort.py` | 导入修改、`STrack` 置信度检测、Step 3.5 优先重连 |

---

## 5. 参数说明

| 参数 | 默认值 | 说明 |
|-----|--------|------|
| `conf_drop_thresh` | 0.3 | 置信度下降阈值（30%视为遮挡） |
| `max_move_ratio` 初始 | 2.0 | 允许移动的目标大小倍数 |
| `max_move_ratio` 增长 | 0.1/帧 | 遮挡越久允许距离越大 |
| `track_buffer` | 90 | 丢失轨迹保留帧数（3秒@30fps） |

---

## 6. 使用方法

### 纯跟踪（track_video.py）
```bash
python track_video.py \
    --video /path/to/video.mp4 \
    --yolo-weights /path/to/yolo.pt \
    --output tracking_result.txt \
    --draw --draw-video output.mp4 \
    --roi "0.1,0,1,1,rel"
```

### 跟踪+动作识别（yolo_ftosort_slowfast.py）
```bash
python tools/inference/yolo_ftosort_slowfast.py \
    --video /path/to/video.mp4 \
    --yolo-weights /path/to/yolo.pt \
    --slowfast-config configs/detection/pigava/slowfast_r50_pigava_no_base_full.py \
    --slowfast-weights work_dirs/.../best.pth \
    --output output.mp4 \
    --roi "0.1,0,1,1,rel"
```

---

## 7. 改进效果

| 指标 | 改进前 | 改进后 |
|-----|--------|--------|
| 遮挡后 ID 保持 | ❌ 分配新 ID | ✅ 恢复原 ID |
| object_avg 稳定性 | ❌ 被遮挡拉低 | ✅ 补偿保持稳定 |
| 死角重连 | ❌ 失败 | ✅ 3秒内可重连 |

---

## 8. 注意事项

1. **ReID 特征**：如果启用 `--with-reid`，重连效果更好
2. **缓存清理**：修改代码后需清除 `__pycache__`
3. **调试输出**：正式使用时可注释掉 print 语句减少输出

---

*最后更新: 2025-01-28*

