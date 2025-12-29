# Mikel Broström 🔥 Yolo Tracking 🧾 AGPL-3.0 license
from collections import OrderedDict, deque

import numpy as np


class TrackState(object):
    New = 0
    Tracked = 1
    Lost = 2
    LongLost = 3
    Removed = 4


class BaseTrack(object):
    _count = 0

    track_id = 0
    is_activated = False
    state = TrackState.New

    history = OrderedDict()
    features = []
    curr_feature = None
    score = 0
    start_frame = 0
    frame_id = 0
    time_since_update = 0
    object_avg = 0.0
    
    # ========== 遮挡检测（基于置信度下降）==========
    _occluded_count = 0                  # 当前被遮挡的目标数量
    _conf_drop_thresh = 0.3              # 置信度下降阈值：下降超过30%视为遮挡
    _stable_object_count = 0.0           # 稳定的目标数量

    # multi-camera
    location = (np.inf, np.inf)

    @property
    def end_frame(self):
        return self.frame_id

    @staticmethod
    def next_id():
        BaseTrack._count += 1
        return BaseTrack._count
    
    @staticmethod
    def get_id():
        return BaseTrack._count

    @staticmethod
    def stack_object(detected_count=0.0, occluded_count=0, count=1.0):
        """
        改进的目标数量统计，基于置信度下降检测遮挡
        
        Args:
            detected_count: 当前帧检测到的目标数量
            occluded_count: 当前帧被遮挡的目标数量（置信度突然下降的）
            count: 当前帧数
        
        逻辑：
        1. 使用 detected_count + occluded_count 作为"补偿后的目标数量"
        2. 被遮挡的目标仍然计入 object_avg，不会导致均值下降
        """
        # 补偿后的目标数量 = 检测到的 + 被遮挡的
        compensated_count = detected_count + occluded_count
        
        # 更新稳定目标数量（取最大值，因为遮挡只会减少检测数）
        if compensated_count > BaseTrack._stable_object_count:
            BaseTrack._stable_object_count = compensated_count
        
        # 使用补偿后的值更新 object_avg
        if count <= 1:
            BaseTrack.object_avg = compensated_count
        else:
            # EMA 更新，权重随帧数增加而减小
            alpha = min(0.1, 2.0 / count)
            BaseTrack.object_avg = BaseTrack.object_avg * (1 - alpha) + compensated_count * alpha
        
        # 对 object_avg 四舍五入
        BaseTrack.object_avg = round(BaseTrack.object_avg)
        
        # 调试输出
        if occluded_count > 0:
            print(f"[OCCLUSION] Frame {int(count)}: "
                  f"检测={int(detected_count)}, 遮挡={int(occluded_count)}, "
                  f"补偿后={int(compensated_count)}, object_avg={BaseTrack.object_avg}")
        elif int(count) % 100 == 0:
            print(f"[OBJECT_AVG] Frame {int(count)}: "
                  f"检测={int(detected_count)}, object_avg={BaseTrack.object_avg}")
        
        return BaseTrack.object_avg
    
    @staticmethod
    def clear_object_history():
        """清除目标历史（用于重置）"""
        BaseTrack._occluded_count = 0
        BaseTrack._stable_object_count = 0.0
        BaseTrack.object_avg = 0.0

    def activate(self, *args):
        raise NotImplementedError

    def predict(self):
        raise NotImplementedError

    def update(self, *args, **kwargs):
        raise NotImplementedError

    def mark_lost(self):
        self.state = TrackState.Lost

    def mark_long_lost(self):
        self.state = TrackState.LongLost

    def mark_removed(self):
        self.state = TrackState.Removed

    @staticmethod
    def clear_count():
        BaseTrack._count = 0
        BaseTrack.clear_object_history()  # 同时清除目标历史
