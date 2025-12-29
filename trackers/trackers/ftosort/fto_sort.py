# Mikel Broström 🔥 Yolo Tracking 🧾 AGPL-3.0 license

import numpy as np
from collections import deque

from boxmot.appearance.reid_auto_backend import ReidAutoBackend
from boxmot.motion.cmc.sof import SOF
from boxmot.motion.kalman_filters.xywh_kf import KalmanFilterXYWH
from boxmot.trackers.ftosort.basetrack import BaseTrack, TrackState
from boxmot.utils.matching import (embedding_distance, fuse_score,
                                   iou_distance, biou_distance, linear_assignment)
from boxmot.utils.ops import xywh2xyxy, xyxy2xywh
from boxmot.trackers.basetracker import BaseTracker
from boxmot.utils import PerClassDecorator


class STrack(BaseTrack):
    shared_kalman = KalmanFilterXYWH()

    def __init__(self, det, feat=None, feat_history=50, max_obs=50):
        # wait activate
        self.xywh = xyxy2xywh(det[0:4])  # (x1, y1, x2, y2) --> (xc, yc, w, h)
        self.conf = det[4]
        self.cls = det[5]
        self.det_ind = det[6]
        self.max_obs = max_obs
        self.kalman_filter = None
        self.mean, self.covariance = None, None
        self.is_activated = False
        self.cls_hist = []  # (cls id, freq)
        self.update_cls(self.cls, self.conf)
        self.history_observations = deque([], maxlen=self.max_obs)

        self.tracklet_len = 0

        self.smooth_feat = None
        self.curr_feat = None
        if feat is not None:
            self.update_features(feat)
        self.features = deque([], maxlen=feat_history)
        self.alpha = 0.9

        self.stationary_frame_count = 0  # New attribute to count frames object has not moved
        #self.last_position = self.xywh.copy()  # Store the last position for comparison
        self.last_position = 0  # Store the last position for comparison
        
        # ========== 置信度下降检测（遮挡判断）==========
        self.conf_history = deque(maxlen=10)  # 保存最近10帧的置信度
        self.conf_history.append(self.conf)
        self.is_occluded = False              # 是否被遮挡
        self.stable_conf = self.conf          # 稳定期置信度（遮挡前）
        
        # 遮挡前状态保存（用于重连）
        self.pre_occlusion_xyxy = None        # 遮挡前的位置
        self.pre_occlusion_feat = None        # 遮挡前的外观特征
        self.occlusion_start_frame = 0        # 遮挡开始帧

    def check_if_stationary(self, movement_threshold=0.01):
        """Check if the track has moved based on IoU or distance threshold"""
        # Calculate the Euclidean distance or use IoU to measure movement\

        # print("self.last_position :", self.last_position)
        # print("current_position :", self.xywh)        

        # if self.stationary_frame_count == 0:
        #     self.last_position = self.xywh.copy()
        #     self.stationary_frame_count += 1
        #     return 0

        current_position = self.xywh.copy()
        movement = np.linalg.norm(self.last_position - current_position)        
        
        # Update the stationary_frame_count if movement is below the threshold
        if movement < movement_threshold:
            # print("self.stationary_frame_count :", self.stationary_frame_count)
            # print("self.last_position :", self.last_position)
            # print("current_position :", current_position)
            # print("movement :", movement, "\n")
            self.stationary_frame_count += 1
        else:
            self.stationary_frame_count = 0  # Reset if the object moves

        # Update last position
        self.last_position = current_position

        return self.stationary_frame_count

    def update_features(self, feat):
        feat /= np.linalg.norm(feat)
        self.curr_feat = feat
        if self.smooth_feat is None:
            self.smooth_feat = feat
        else:
            self.smooth_feat = self.alpha * self.smooth_feat + (1 - self.alpha) * feat
        self.features.append(feat)
        self.smooth_feat /= np.linalg.norm(self.smooth_feat)

    def update_cls(self, cls, conf):
        if len(self.cls_hist) > 0:
            max_freq = 0
            found = False
            for c in self.cls_hist:
                if cls == c[0]:
                    c[1] += conf
                    found = True

                if c[1] > max_freq:
                    max_freq = c[1]
                    self.cls = c[0]
            if not found:
                self.cls_hist.append([cls, conf])
                self.cls = cls
        else:
            self.cls_hist.append([cls, conf])
            self.cls = cls

    def predict(self):
        mean_state = self.mean.copy()
        if self.state != TrackState.Tracked:
            mean_state[6] = 0
            mean_state[7] = 0

        self.mean, self.covariance = self.kalman_filter.predict(
            mean_state, self.covariance
        )

    @staticmethod
    def multi_predict(stracks):
        if len(stracks) > 0:
            multi_mean = np.asarray([st.mean.copy() for st in stracks])
            multi_covariance = np.asarray([st.covariance for st in stracks])
            for i, st in enumerate(stracks):
                if st.state != TrackState.Tracked:
                    multi_mean[i][6] = 0
                    multi_mean[i][7] = 0
            multi_mean, multi_covariance = STrack.shared_kalman.multi_predict(
                multi_mean, multi_covariance
            )
            for i, (mean, cov) in enumerate(zip(multi_mean, multi_covariance)):
                stracks[i].mean = mean
                stracks[i].covariance = cov

    @staticmethod
    def multi_gmc(stracks, H=np.eye(2, 3)):
        if len(stracks) > 0:
            multi_mean = np.asarray([st.mean.copy() for st in stracks])
            multi_covariance = np.asarray([st.covariance for st in stracks])

            R = H[:2, :2]
            R8x8 = np.kron(np.eye(4, dtype=float), R)
            t = H[:2, 2]

            for i, (mean, cov) in enumerate(zip(multi_mean, multi_covariance)):
                mean = R8x8.dot(mean)
                mean[:2] += t
                cov = R8x8.dot(cov).dot(R8x8.transpose())

                stracks[i].mean = mean
                stracks[i].covariance = cov

    def object_stack(self, detected_count, occluded_count, frame_id):
        """
        更新目标数量统计
        
        Args:
            detected_count: 当前帧检测到的目标数量
            occluded_count: 当前帧被遮挡的目标数量（置信度下降的轨迹）
            frame_id: 当前帧号
        """
        self.object_avg = self.stack_object(detected_count, occluded_count, frame_id)        
        #print("self.object_avg :", self.object_avg)

    def activate(self, kalman_filter, frame_id):
        """Start a new tracklet"""
        self.kalman_filter = kalman_filter
        self.id = self.next_id()

        #print(f"self.id : {self.id}, frame_id : {frame_id}")
        if(frame_id == 1):
            self.object_avg = self.id
        #print(f"self.object_avg : {self.object_avg}")

        self.mean, self.covariance = self.kalman_filter.initiate(self.xywh)

        self.tracklet_len = 0
        self.state = TrackState.Tracked
        if frame_id == 1:
            self.is_activated = True
        self.frame_id = frame_id
        self.start_frame = frame_id

        # self.last_position = self.xywh
        # if self.stationary_frame_count == 0:
        #     self.stationary_frame_count = 1

    def re_activate(self, new_track, frame_id, new_id=False):
        self.mean, self.covariance = self.kalman_filter.update(
            self.mean, self.covariance, new_track.xywh
        )
        if new_track.curr_feat is not None:
            self.update_features(new_track.curr_feat)
        self.tracklet_len = 0
        self.state = TrackState.Tracked
        self.is_activated = True
        self.frame_id = frame_id

        #print(f"self.id : {self.id}, frame_id : {frame_id}")

        if new_id:
            self.id = self.next_id()
        self.conf = new_track.conf
        self.cls = new_track.cls
        self.det_ind = new_track.det_ind

        self.update_cls(new_track.cls, new_track.conf)

    def activate_match(self, new_track, frame_id, kalman_filter, new_id=False):
        self.kalman_filter = kalman_filter
        self.mean, self.covariance = self.kalman_filter.initiate(self.xywh)

        # self.last_position = new_track.xywh
        # if self.stationary_frame_count == 0:
        #     self.stationary_frame_count = 1
        
        if self.curr_feat is not None:
            self.update_features(new_track.curr_feat)
        self.state = TrackState.Tracked
        self.is_activated = True
        self.frame_id = frame_id
        if new_id:
            self.id = self.next_id()
        self.conf = self.conf
        self.cls = self.cls
        self.det_ind = self.det_ind        
        self.update_cls(self.cls, self.conf)
        self.id = new_track.get_id()

    def update(self, new_track, frame_id):
        """
        Update a matched track
        :type new_track: STrack
        :type frame_id: int
        :type update_feature: bool
        :return:
        """
        self.frame_id = frame_id
        self.tracklet_len += 1

        self.history_observations.append(self.xyxy)

        self.mean, self.covariance = self.kalman_filter.update(
            self.mean, self.covariance, new_track.xywh
        )
        self.last_position = new_track.xywh
        if self.stationary_frame_count == 0:
            self.stationary_frame_count = 1

        if new_track.curr_feat is not None:
            self.update_features(new_track.curr_feat)

        self.state = TrackState.Tracked
        self.is_activated = True

        # ========== 置信度下降检测（遮挡判断）==========
        old_conf = self.conf
        new_conf = new_track.conf
        self.conf_history.append(new_conf)
        
        # 更新稳定置信度（取历史最高值的移动平均）
        if new_conf > self.stable_conf * 0.9:
            self.stable_conf = self.stable_conf * 0.9 + new_conf * 0.1
        
        # 检测置信度突然下降（遮挡）
        conf_drop_thresh = 0.3  # 置信度下降超过30%视为遮挡
        if self.stable_conf > 0 and new_conf < self.stable_conf * (1 - conf_drop_thresh):
            if not self.is_occluded:
                self.is_occluded = True
                # ★ 保存遮挡前的状态（用于后续重连）
                self.pre_occlusion_xyxy = self.xyxy.copy()
                self.pre_occlusion_feat = self.smooth_feat.copy() if self.smooth_feat is not None else None
                self.occlusion_start_frame = frame_id
                print(f"[CONF_DROP] Frame {frame_id}: ID {self.id} 置信度下降! "
                      f"{old_conf:.2f} -> {new_conf:.2f} (稳定值: {self.stable_conf:.2f}), 保存遮挡前状态")
        else:
            if self.is_occluded:
                print(f"[CONF_RECOVER] Frame {frame_id}: ID {self.id} 置信度恢复! "
                      f"{new_conf:.2f} (稳定值: {self.stable_conf:.2f})")
                # 清除遮挡状态
                self.pre_occlusion_xyxy = None
                self.pre_occlusion_feat = None
            self.is_occluded = False
        
        self.conf = new_conf
        self.cls = new_track.cls
        self.det_ind = new_track.det_ind
        self.update_cls(new_track.cls, new_track.conf)

    @property
    def xyxy(self):
        """Convert bounding box to format `(min x, min y, max x, max y)`, i.e.,
        `(top left, bottom right)`.
        """
        if self.mean is None:
            ret = self.xywh.copy()  # (xc, yc, w, h)
        else:
            ret = self.mean[:4].copy()  # kf (xc, yc, w, h)
        ret = xywh2xyxy(ret)
        return ret


class FTOSORT(BaseTracker):
    def __init__(
        self,
        reid_weights,
        device='cuda:0',
        fp16=False,
        per_class=False,
        # MOT17 original parmeter
        # track_high_thresh: float = 0.6,
        # match_thresh: float = 0.8,
        # Modi parmeter
        track_high_thresh: float = 0.17,
        match_thresh: float = 0.65,
        track_low_thresh: float = 0.1,
        #new_track_thresh: float = 0.7,
        new_track_thresh: float = 0.62,
        track_buffer: int = 60,
        proximity_thresh: float = 0.8,
        appearance_thresh: float = 0.45,

        frame_rate=30,
        fuse_first_associate: bool = False,
        with_reid: bool = True,
        #with_reid: bool = False,
    ):
        super().__init__()
        self.lost_stracks = []  # type: list[STrack]
        self.removed_stracks = []  # type: list[STrack]
        self.unmove_tracks = []  # New list to store stationary tracks
        BaseTrack.clear_count()

        self.per_class = per_class
        self.track_high_thresh = track_high_thresh
        self.track_low_thresh = track_low_thresh
        self.new_track_thresh = new_track_thresh
        self.match_thresh = match_thresh

        self.buffer_size = int(frame_rate / 30.0 * track_buffer)
        self.kalman_filter = KalmanFilterXYWH()

        # ReID module
        self.proximity_thresh = proximity_thresh
        self.appearance_thresh = appearance_thresh

        self.with_reid = with_reid
        
        if self.with_reid:
            self.model = ReidAutoBackend(
                weights=reid_weights, device=device, half=fp16
            ).model

        self.cmc = SOF()
        self.fuse_first_associate = fuse_first_associate

    @PerClassDecorator
    def update(self, dets: np.ndarray, img: np.ndarray, embs: np.ndarray = None) -> np.ndarray:
        assert isinstance(
            dets, np.ndarray
        ), f"Unsupported 'dets' input format '{type(dets)}', valid format is np.ndarray"
        assert isinstance(
            img, np.ndarray
        ), f"Unsupported 'img_numpy' input format '{type(img)}', valid format is np.ndarray"
        assert (
            len(dets.shape) == 2
        ), "Unsupported 'dets' dimensions, valid number of dimensions is two"
        assert (
            dets.shape[1] == 6
        ), "Unsupported 'dets' 2nd dimension lenght, valid lenghts is 6"

        self.frame_count += 1
        activated_starcks = []
        refind_stracks = []
        lost_stracks = []
        removed_stracks = []

        dets = np.hstack([dets, np.arange(len(dets)).reshape(-1, 1)])
        
        dets = dets[dets[:, 4] > 0.25]
        object_count = dets.shape[0]
        dets = np.hstack([dets, np.arange(len(dets)).reshape(-1, 1)])

        # Remove bad detections
        confs = dets[:, 4]

        # find second round association detections
        second_mask = np.logical_and(confs > self.track_low_thresh, confs < self.track_high_thresh)
        dets_second = dets[second_mask]

        # find first round association detections
        first_mask = confs > self.track_high_thresh
        dets_first = dets[first_mask]

        """Extract embeddings """
        # appearance descriptor extraction
        if self.with_reid:
            if embs is not None:
                features_high = embs
            else:
                # (Ndets x X) [512, 1024, 2048]
                features_high = self.model.get_features(dets_first[:, 0:4], img)

        if len(dets) > 0:
            """Detections"""
            if self.with_reid:
                detections = [STrack(det, f, max_obs=self.max_obs) for (det, f) in zip(dets_first, features_high)]
            else:
                detections = [STrack(det, max_obs=self.max_obs) for (det) in np.array(dets_first)]
        else:
            detections = []

        """ Add newly detected tracklets to active_tracks"""
        unconfirmed = []
        active_tracks = []  # type: list[STrack]
        for track in self.active_tracks:
            if not track.is_activated:
                unconfirmed.append(track)
            else:
                active_tracks.append(track)

        """ Step 2: First association, with high conf detection boxes"""
        strack_pool = joint_stracks(active_tracks, self.lost_stracks)

        # Predict the current location with KF
        STrack.multi_predict(strack_pool)
        
        # Fix camera motion
        warp = self.cmc.apply(img, dets_first)
        STrack.multi_gmc(strack_pool, warp)
        STrack.multi_gmc(unconfirmed, warp)

        # Associate with high conf detection boxes
        ious_dists = iou_distance(strack_pool, detections)
        ious_dists_mask = ious_dists > self.proximity_thresh
        if self.fuse_first_associate:
          ious_dists = fuse_score(ious_dists, detections)

        if self.with_reid:
            emb_dists = embedding_distance(strack_pool, detections) / 2.0
            emb_dists[emb_dists > self.appearance_thresh] = 1.0
            emb_dists[ious_dists_mask] = 1.0
            dists = np.minimum(ious_dists, emb_dists)
        else:
            dists = ious_dists

        matches, u_track, u_detection = linear_assignment(dists, thresh=self.match_thresh) # matches, unmatched_a, unmatched_b

        for itracked, idet in matches:
            track = strack_pool[itracked]
            det = detections[idet]
            if track.state == TrackState.Tracked:
                track.update(detections[idet], self.frame_count)
                activated_starcks.append(track)
            else:
                track.re_activate(det, self.frame_count, new_id=False)
                refind_stracks.append(track)

        """ Step 3: Second association, with low conf detection boxes"""
        if len(dets_second) > 0:
            """Detections"""
            detections_second = [STrack(dets_second, max_obs=self.max_obs) for dets_second in dets_second]
        else:
            detections_second = []

        r_tracked_stracks = [
            strack_pool[i]
            for i in u_track
            if strack_pool[i].state == TrackState.Tracked
        ]
        dists = iou_distance(r_tracked_stracks, detections_second)
        #matches, u_track, u_detection_second = linear_assignment(dists, thresh=0.5)
        matches, u_track, u_detection_second = linear_assignment(dists, thresh=self.track_high_thresh)
        for itracked, idet in matches:
            track = r_tracked_stracks[itracked]
            det = detections_second[idet]
            if track.state == TrackState.Tracked:
                track.update(det, self.frame_count)
                activated_starcks.append(track)
            else:
                track.re_activate(det, self.frame_count, new_id=False)
                refind_stracks.append(track)

        for it in u_track:
            track = r_tracked_stracks[it]
            if not track.state == TrackState.Lost:
                track.mark_lost()
                lost_stracks.append(track)

        """Deal with unconfirmed tracks, usually tracks with only one beginning frame"""
        detections = [detections[i] for i in u_detection]
        ious_dists = iou_distance(unconfirmed, detections)
        ious_dists_mask = ious_dists > self.proximity_thresh

        ious_dists = fuse_score(ious_dists, detections)        
        if self.with_reid:
            emb_dists = embedding_distance(unconfirmed, detections) / 2.0
            emb_dists[emb_dists > self.appearance_thresh] = 1.0
            emb_dists[ious_dists_mask] = 1.0
            dists = np.minimum(ious_dists, emb_dists)
        else:
            dists = ious_dists

        #matches, u_unconfirmed, u_detection = linear_assignment(dists, thresh=0.7)
        matches, u_unconfirmed, u_detection = linear_assignment(dists, thresh=self.track_low_thresh)
        for itracked, idet in matches:
            unconfirmed[itracked].update(detections[idet], self.frame_count)
            activated_starcks.append(unconfirmed[itracked])
        for it in u_unconfirmed:
            track = unconfirmed[it]
            track.mark_removed()
            removed_stracks.append(track)

        """ Step 3.5: 优先重连被遮挡的轨迹 """
        # 找出所有被遮挡过的 lost 轨迹（保存了遮挡前状态）
        occluded_lost = [t for t in self.lost_stracks 
                         if getattr(t, 'pre_occlusion_xyxy', None) is not None]
        
        # 调试：显示被遮挡的 lost 轨迹
        if len(occluded_lost) > 0:
            occluded_ids = [t.id for t in occluded_lost]
            print(f"[OCCLUSION_DEBUG] Frame {self.frame_count}: "
                  f"待重连的遮挡轨迹: {occluded_ids}, 未匹配检测数: {len(u_detection)}")
        
        if len(occluded_lost) > 0 and len(u_detection) > 0:
            # 对未匹配的检测框，优先尝试与被遮挡轨迹匹配
            remaining_dets = list(u_detection)
            
            for occluded_track in occluded_lost:
                if len(remaining_dets) == 0:
                    break
                
                best_det_idx = None
                best_score = float('inf')
                frames_since_occlusion = self.frame_count - occluded_track.occlusion_start_frame
                
                # 根据遮挡时长动态调整阈值：遮挡越久允许距离越大
                # 初始 0.5，每帧增加 0.01，最大 0.95
                max_allowed_dist = min(0.95, 0.5 + frames_since_occlusion * 0.01)
                
                print(f"[OCCLUSION_DEBUG] Frame {self.frame_count}: "
                      f"尝试重连 ID {occluded_track.id} (遮挡帧数: {frames_since_occlusion}, 最大允许距离: {max_allowed_dist:.3f})")
                
                for det_idx in remaining_dets:
                    det = detections[det_idx]
                    
                    # 1. 计算中心点欧式距离（使用遮挡前保存的位置）
                    # 遮挡前位置
                    pre_xyxy = occluded_track.pre_occlusion_xyxy
                    pre_cx = (pre_xyxy[0] + pre_xyxy[2]) / 2
                    pre_cy = (pre_xyxy[1] + pre_xyxy[3]) / 2
                    pre_w = pre_xyxy[2] - pre_xyxy[0]
                    pre_h = pre_xyxy[3] - pre_xyxy[1]
                    
                    # 检测框位置
                    det_xyxy = det.xyxy
                    det_cx = (det_xyxy[0] + det_xyxy[2]) / 2
                    det_cy = (det_xyxy[1] + det_xyxy[3]) / 2
                    
                    # 中心点距离（归一化到目标大小）
                    center_dist = np.sqrt((pre_cx - det_cx)**2 + (pre_cy - det_cy)**2)
                    norm_dist = center_dist / max(pre_w, pre_h, 1)  # 归一化
                    
                    # 也计算 IoU 距离作为参考
                    iou_dist = iou_distance([occluded_track], [det])[0][0]
                    
                    # 2. 如果有外观特征，计算特征距离
                    feat_dist = 1.0
                    has_feat = False
                    if occluded_track.pre_occlusion_feat is not None and det.curr_feat is not None:
                        feat_dist = np.dot(occluded_track.pre_occlusion_feat, det.curr_feat)
                        feat_dist = 1 - feat_dist  # 转换为距离
                        has_feat = True
                    
                    # 综合评分：使用归一化中心点距离
                    if has_feat:
                        score = norm_dist * 0.6 + feat_dist * 0.4
                    else:
                        score = norm_dist  # 无特征时仅用中心点距离
                    
                    # 判断是否可接受：归一化距离小于阈值（允许移动 N 倍目标大小）
                    # 遮挡时间越长，允许移动越远
                    max_move_ratio = 2.0 + frames_since_occlusion * 0.1  # 最多允许移动 N 倍目标大小
                    is_acceptable = norm_dist < max_move_ratio
                    
                    print(f"[OCCLUSION_DEBUG]   检测框 {det_idx}: "
                          f"中心距离={center_dist:.0f}px, 归一化={norm_dist:.2f}, iou_dist={iou_dist:.3f}, "
                          f"{'✓ 候选' if is_acceptable else '✗ 距离过大'}")
                    
                    if score < best_score and is_acceptable and norm_dist < max_move_ratio:
                        best_score = score
                        best_det_idx = det_idx
                
                # 找到匹配的检测框
                if best_det_idx is not None:
                    det = detections[best_det_idx]
                    remaining_dets.remove(best_det_idx)
                    
                    # 恢复原 ID
                    occluded_track.re_activate(det, self.frame_count, new_id=False)
                    occluded_track.is_occluded = False
                    occluded_track.pre_occlusion_xyxy = None
                    occluded_track.pre_occlusion_feat = None
                    refind_stracks.append(occluded_track)
                    
                    # 从 u_detection 中移除
                    u_detection = [i for i in u_detection if i != best_det_idx]
                    
                    print(f"[OCCLUSION_RECOVER] Frame {self.frame_count}: "
                          f"★★★ ID {occluded_track.id} 遮挡后重连成功! (best_score={best_score:.3f}) ★★★")
                else:
                    print(f"[OCCLUSION_DEBUG] Frame {self.frame_count}: "
                          f"ID {occluded_track.id} 未找到匹配的检测框")
        
        """ Step 4: Init new stracks"""
        # for inew in u_detection:
        #     track = detections[inew]
        #     #print("track.conf :", track.conf)
        #     if track.conf < self.new_track_thresh:
        #         continue

        #     track.activate(self.kalman_filter, self.frame_count)
        #     activated_starcks.append(track)

        for inew in u_detection:
            track = detections[inew]
            if track.conf < self.new_track_thresh:
                continue

            # print(f"=========================================================================")
            # for attr, value in vars(track).items():
            #     print(f"  {attr}: {value}")

            if((self.frame_count > 1) and (track.get_id() > track.object_avg)):
                min_dist = float('inf')
                best_track = None
                for lost_track in self.lost_stracks:
                    # print("aa")
                    dist = iou_distance([lost_track], [track])[0][0]  # IOU distance 사용
                    # print("dist :", dist)
                    if dist < min_dist:
                        min_dist = dist
                        best_track = lost_track
                
                if best_track is not None:
                    track.activate_match(best_track, self.frame_count, self.kalman_filter, new_id=False)
                else:
                    #track.activate(self.kalman_filter, self.frame_count)
                    for existing_track in self.active_tracks:
                    # IoU 거리 계산
                        dist = biou_distance([track], [existing_track])[0][0]
                        if dist < min_dist:
                            min_dist = dist
                            best_match = existing_track
                    #if best_match and min_dist < self.match_thresh:  # match_thresh는 적절한 임계값으로 설정
                    if best_match:
                        #track.activate_match_2(best_match, self.frame_count, self.kalman_filter, new_id=False)
                        track.activate_match(best_match, self.frame_count, self.kalman_filter, new_id=False)
                    else:
                        # 매칭되는 트랙이 없으면, 그대로 새로운 트랙을 생성
                        track.activate(self.kalman_filter, self.frame_count)
            else:
                track.activate(self.kalman_filter, self.frame_count)
                
            #track.activate(self.kalman_filter, self.frame_count)
            activated_starcks.append(track)

        # 统计被遮挡的目标数量（置信度下降的轨迹）
        occluded_count = sum(1 for t in (activated_starcks + refind_stracks) 
                             if getattr(t, 'is_occluded', False))
        
        # 使用第一个激活的轨迹来更新 object_avg
        if activated_starcks:
            activated_starcks[0].object_stack(object_count, occluded_count, self.frame_count)
        elif refind_stracks:
            refind_stracks[0].object_stack(object_count, occluded_count, self.frame_count)
 
        """ Step 5: Update state"""
        for track in self.lost_stracks:
            if self.frame_count - track.end_frame > self.max_age:
                track.mark_removed()
                removed_stracks.append(track)
        
        for track in self.active_tracks:
            if track.check_if_stationary(movement_threshold=2.0) > 30:  # 30 frames threshold
                # Mark the track as stationary
                self.unmove_tracks.append(track)

        #Also check for unmoved tracks in lost_stracks if necessary
        # for track in self.lost_stracks:
        #     if track.check_if_stationary(movement_threshold=2.0) > 15:
        #         self.unmove_tracks.append(track)
        #         self.lost_stracks.remove(track)

        #print("self.unmove_tracks :", self.unmove_tracks)

        """ Merge """
        self.active_tracks = [
            t for t in self.active_tracks if t.state == TrackState.Tracked
        ]
        self.active_tracks = joint_stracks(self.active_tracks, activated_starcks)
        self.active_tracks = joint_stracks(self.active_tracks, refind_stracks)
        self.active_tracks = joint_stracks(self.active_tracks, self.unmove_tracks)
        self.lost_stracks = sub_stracks(self.lost_stracks, self.active_tracks)
        self.lost_stracks.extend(lost_stracks)
        self.lost_stracks = sub_stracks(self.lost_stracks, self.removed_stracks)
        self.removed_stracks.extend(removed_stracks)
        self.active_tracks, self.lost_stracks = remove_duplicate_stracks(
            self.active_tracks, self.lost_stracks
        )

        output_stracks = [track for track in self.active_tracks if track.is_activated]
        outputs = []
        for t in output_stracks:
            output = []
            output.extend(t.xyxy)
            output.append(t.id)
            output.append(t.conf)
            output.append(t.cls)
            output.append(t.det_ind)
            outputs.append(output)

        outputs = np.asarray(outputs)
        return outputs


def joint_stracks(tlista, tlistb):
    exists = {}
    res = []
    for t in tlista:
        exists[t.id] = 1
        res.append(t)
    for t in tlistb:
        tid = t.id
        if not exists.get(tid, 0):
            exists[tid] = 1
            res.append(t)
    return res


def sub_stracks(tlista, tlistb):
    stracks = {}
    for t in tlista:
        stracks[t.id] = t
    for t in tlistb:
        tid = t.id
        if stracks.get(tid, 0):
            del stracks[tid]
    return list(stracks.values())


def remove_duplicate_stracks(stracksa, stracksb):
    pdist = iou_distance(stracksa, stracksb)
    pairs = np.where(pdist < 0.15)
    dupa, dupb = list(), list()
    for p, q in zip(*pairs):
        timep = stracksa[p].frame_id - stracksa[p].start_frame
        timeq = stracksb[q].frame_id - stracksb[q].start_frame
        if timep > timeq:
            dupb.append(q)
        else:
            dupa.append(p)
    resa = [t for i, t in enumerate(stracksa) if i not in dupa]
    resb = [t for i, t in enumerate(stracksb) if i not in dupb]
    return resa, resb
