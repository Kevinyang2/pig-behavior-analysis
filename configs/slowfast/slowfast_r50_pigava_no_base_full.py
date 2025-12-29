"""Full (no _base_) config for training SlowFast-R50 on pig_AVA (AVA-like).

This file is intentionally a *standalone* config: it does NOT inherit from any
base config via `_base_`.

=================================================================================
重要: 使用前请修改以下路径为你的实际数据集路径!

数据集目录结构应为:
pig_AVA/
├── frames/                        # 视频帧目录
│   ├── video_001/
│   │   ├── img_000001.jpg
│   │   └── ...
│   └── ...
└── annotations/                   # 标注目录
    ├── train.csv                  # 训练标注
    ├── val.csv                    # 验证标注
    ├── ava_action_list_*.pbtxt    # 动作类别映射
    ├── ava_*_excluded_*.csv       # 排除时间戳
    └── ava_dense_proposals_*.pkl  # 检测框候选
=================================================================================
"""

# -----------------------
# Dataset / paths (请修改为你的路径)
# -----------------------
# TODO: 修改以下路径
DATA_ROOT = '/path/to/your/pig_AVA'  # <-- 修改为你的数据集根目录

ann_file_train = ff'{DATA_ROOT}/annotations/train.csv'  # 训练标注（AVA CSV）
ann_file_val = ff'{DATA_ROOT}/annotations/val.csv'  # 验证标注（AVA CSV）
anno_root = ff'{DATA_ROOT}/annotations'  # 标注根目录（pbtxt/csv/exclude/proposals）
data_root = ff'{DATA_ROOT}/frames'  # rawframes 根目录：<video_id>/img_******.jpg
dataset_type = 'AVADataset'  # 数据集类型（AVA 风格 STAD）
# NOTE: 采用离线 meta（更快）：从 pkl 读取每个视频的 total_frames，避免训练时扫目录。
rawframes_meta = ff'{DATA_ROOT}/annotations/pigava_total_frames.pkl'
default_hooks = dict(  # 默认 hooks：ckpt/日志/lr/计时等
    checkpoint=dict(interval=1, save_best='auto', type='CheckpointHook'),
    logger=dict(ignore_last=False, interval=20, type='LoggerHook'),
    param_scheduler=dict(type='ParamSchedulerHook'),
    runtime_info=dict(type='RuntimeInfoHook'),
    sampler_seed=dict(type='DistSamplerSeedHook'),
    sync_buffers=dict(type='SyncBuffersHook'),
    timer=dict(type='IterTimerHook'))
default_scope = 'mmaction'  # 默认 registry scope
env_cfg = dict(
    cudnn_benchmark=False,  # cudnn benchmark 开关
    dist_cfg=dict(backend='nccl'),  # 分布式通信后端
    mp_cfg=dict(mp_start_method='fork', opencv_num_threads=0))  # 多进程与 OpenCV 线程

# -----------------------
# AVA files / naming / time mapping
# -----------------------
exclude_file_train = ff'{DATA_ROOT}/annotations/ava_train_excluded_timestamps_v2.2.csv'  # 训练排除时间戳
exclude_file_val = ff'{DATA_ROOT}/annotations/ava_val_excluded_timestamps_v2.2.csv'  # 验证排除时间戳
label_file = ff'{DATA_ROOT}/annotations/ava_action_list_v2.2_for_activitynet_2019.pbtxt'  # label map
proposal_file_train = ff'{DATA_ROOT}/annotations/ava_dense_proposals_train.gt.pkl'  # 训练 proposals
proposal_file_val = ff'{DATA_ROOT}/annotations/ava_dense_proposals_val.gt.pkl'  # 验证 proposals
file_client_args = dict(io_backend='disk')  # rawframes 读取后端（disk）
filename_tmpl = 'img_{:06}.jpg'  # rawframe 文件名模板
start_index = 0  # 帧索引起点偏移
fps = 30  # timestamp->帧索引映射 FPS
timestamp_start = 0  # timestamp 起点（用于采样中心帧）
timestamp_end = 600  # timestamp 终点（用于采样范围）

# -----------------------
# Runner / logging
# -----------------------
launcher = 'none'  # 分布式 launcher（none/pytorch/slurm/mpi）
load_from = None  # 加载指定 checkpoint（不含优化器状态）
log_level = 'INFO'  # 日志等级
log_processor = dict(by_epoch=True, type='LogProcessor', window_size=20)  # 日志统计窗口

# -----------------------
# Model
# -----------------------
url = 'https://download.openmmlab.com/mmaction/recognition/slowfast/slowfast_r50_8x8x1_256e_kinetics400_rgb/slowfast_r50_8x8x1_256e_kinetics400_rgb_20200716-73547d2b.pth'  # 预训练权重（Kinetics400）
model = dict(  # 模型结构（SlowFast backbone + AVA RoI head）
    _scope_='mmdet',
    backbone=dict(
        channel_ratio=8,
        fast_pathway=dict(
            base_channels=8,
            conv1_kernel=(
                5,
                7,
                7,
            ),
            conv1_stride_t=1,
            depth=50,
            lateral=False,
            pool1_stride_t=1,
            pretrained=None,
            spatial_strides=(
                1,
                2,
                2,
                1,
            ),
            type='resnet3d'),
        pretrained=None,
        resample_rate=4,
        slow_pathway=dict(
            conv1_kernel=(
                1,
                7,
                7,
            ),
            conv1_stride_t=1,
            depth=50,
            dilations=(
                1,
                1,
                1,
                1,
            ),
            fusion_kernel=7,
            inflate=(
                0,
                0,
                1,
                1,
            ),
            lateral=True,
            pool1_stride_t=1,
            pretrained=None,
            spatial_strides=(
                1,
                2,
                2,
                1,
            ),
            type='resnet3d'),
        speed_ratio=4,
        type='mmaction.ResNet3dSlowFast'),
    data_preprocessor=dict(
        format_shape='NCTHW',
        mean=[
            123.675,
            116.28,
            103.53,
        ],
        std=[
            58.395,
            57.12,
            57.375,
        ],
        type='mmaction.ActionDataPreprocessor'),
    init_cfg=dict(
        checkpoint=
        'https://download.openmmlab.com/mmaction/recognition/slowfast/slowfast_r50_8x8x1_256e_kinetics400_rgb/slowfast_r50_8x8x1_256e_kinetics400_rgb_20200716-73547d2b.pth',
        type='Pretrained'),
    roi_head=dict(
        bbox_head=dict(
            background_class=True,
            dropout_ratio=0.5,
            in_channels=2304,
            multilabel=False,
            # num_classes includes background (id=0). For 2 actions => 3.
            num_classes=3,
            # Default topk=(3,5) requires k < num_classes, so set smaller.
            topk=(1, 2),
            type='BBoxHeadAVA'),
        bbox_roi_extractor=dict(
            output_size=8,
            roi_layer_type='RoIAlign',
            type='SingleRoIExtractor3D',
            with_temporal_pool=True),
        type='AVARoIHead'),
    test_cfg=dict(rcnn=None),
    train_cfg=dict(
        rcnn=dict(
            assigner=dict(
                min_pos_iou=0.5,
                neg_iou_thr=0.5,
                pos_iou_thr=0.5,
                type='MaxIoUAssignerAVA'),
            pos_weight=1.0,
            sampler=dict(
                add_gt_as_proposals=True,
                neg_pos_ub=-1,
                num=32,
                pos_fraction=1,
                type='RandomSampler'))),
    type='FastRCNN')  # mmdet 的 FastRCNN 框架
optim_wrapper = dict(  # 优化器与梯度裁剪
    clip_grad=dict(max_norm=40, norm_type=2),
    optimizer=dict(lr=0.0001, momentum=0.9, type='SGD', weight_decay=1e-05))
param_scheduler = [  # 学习率策略（warmup + cosine）
    dict(
        begin=0,
        by_epoch=True,
        convert_to_iter_based=True,
        end=2,
        start_factor=0.1,
        type='LinearLR'),
    dict(
        T_max=8,
        begin=2,
        by_epoch=True,
        convert_to_iter_based=True,
        end=10,
        eta_min=0,
        type='CosineAnnealingLR'),
]
randomness = dict(deterministic=False, diff_rank_seed=False, seed=42)  # 随机性设置
resume = False  # 是否断点续训（也可用 --resume）
test_cfg = dict(type='TestLoop')  # 测试 loop
test_dataloader = dict(
    batch_size=4,
    dataset=dict(
        ann_file=f'{DATA_ROOT}/annotations/val.csv',
        data_prefix=dict(img=f'{DATA_ROOT}/frames'),
        exclude_file=
        f'{DATA_ROOT}/annotations/ava_val_excluded_timestamps_v2.2.csv',
        filename_tmpl='img_{:06}.jpg',
        fps=30,
        label_file=
        f'{DATA_ROOT}/annotations/ava_action_list_v2.2_for_activitynet_2019.pbtxt',
        pipeline=[
            dict(type='LoadTotalFramesFromMeta', meta_path=rawframes_meta),
            dict(
                clip_len=32,
                frame_interval=2,
                test_mode=True,
                type='SampleAVAFrames'),
            dict(io_backend='disk', type='RawFrameDecode'),
            dict(scale=(
                -1,
                256,
            ), type='Resize'),
            dict(collapse=True, input_format='NCTHW', type='FormatShape'),
            dict(type='PackActionInputs'),
        ],
        proposal_file=
        f'{DATA_ROOT}/annotations/ava_dense_proposals_val.gt.pkl',
        start_index=0,
        test_mode=True,
        timestamp_end=600,
        timestamp_start=0,
        num_classes=3,
        custom_classes=[1, 2],
        type='AVADataset'),
    num_workers=2,
    persistent_workers=True,
    sampler=dict(shuffle=False, type='DefaultSampler'))
test_evaluator = dict(
    ann_file=f'{DATA_ROOT}/annotations/val.csv',
    exclude_file=
    f'{DATA_ROOT}/annotations/ava_val_excluded_timestamps_v2.2.csv',
    label_file=
    f'{DATA_ROOT}/annotations/ava_action_list_v2.2_for_activitynet_2019.pbtxt',
    num_classes=3,
    custom_classes=[1, 2],
    type='AVAMetric')
timestamp_end = 600  # 同上：timestamp 终点
timestamp_start = 0  # 同上：timestamp 起点
train_cfg = dict(  # 训练 loop：10 epoch；从第 1 epoch 开始做验证；每 1 epoch 验证一次
    max_epochs=10, type='EpochBasedTrainLoop', val_begin=1, val_interval=1)
train_dataloader = dict(
    batch_size=4,
    dataset=dict(
        ann_file=f'{DATA_ROOT}/annotations/train.csv',
        data_prefix=dict(img=f'{DATA_ROOT}/frames'),
        exclude_file=
        f'{DATA_ROOT}/annotations/ava_train_excluded_timestamps_v2.2.csv',
        filename_tmpl='img_{:06}.jpg',
        fps=30,
        label_file=
        f'{DATA_ROOT}/annotations/ava_action_list_v2.2_for_activitynet_2019.pbtxt',
        pipeline=[
            dict(type='LoadTotalFramesFromMeta', meta_path=rawframes_meta),
            dict(clip_len=32, frame_interval=2, type='SampleAVAFrames'),
            dict(io_backend='disk', type='RawFrameDecode'),
            dict(scale_range=(
                256,
                320,
            ), type='RandomRescale'),
            dict(size=256, type='RandomCrop'),
            dict(flip_ratio=0.5, type='Flip'),
            dict(collapse=True, input_format='NCTHW', type='FormatShape'),
            dict(type='PackActionInputs'),
        ],
        proposal_file=
        f'{DATA_ROOT}/annotations/ava_dense_proposals_train.gt.pkl',
        start_index=0,
        timestamp_end=600,
        timestamp_start=0,
        num_classes=3,
        custom_classes=[1, 2],
        type='AVADataset'),
    num_workers=4,
    persistent_workers=True,
    sampler=dict(shuffle=True, type='DefaultSampler'))
train_pipeline = [  # 训练 pipeline（采样/解码/增强/打包）
    dict(type='LoadTotalFramesFromMeta', meta_path=rawframes_meta),
    dict(clip_len=32, frame_interval=2, type='SampleAVAFrames'),
    dict(io_backend='disk', type='RawFrameDecode'),
    dict(scale_range=(
        256,
        320,
    ), type='RandomRescale'),
    dict(size=256, type='RandomCrop'),
    dict(flip_ratio=0.5, type='Flip'),
    dict(collapse=True, input_format='NCTHW', type='FormatShape'),
    dict(type='PackActionInputs'),
]
val_cfg = dict(type='ValLoop')  # 验证 loop
val_dataloader = dict(
    batch_size=1,
    dataset=dict(
        ann_file=f'{DATA_ROOT}/annotations/val.csv',
        data_prefix=dict(img=f'{DATA_ROOT}/frames'),
        exclude_file=
        f'{DATA_ROOT}/annotations/ava_val_excluded_timestamps_v2.2.csv',
        filename_tmpl='img_{:06}.jpg',
        fps=30,
        label_file=
        f'{DATA_ROOT}/annotations/ava_action_list_v2.2_for_activitynet_2019.pbtxt',
        pipeline=[
            dict(type='LoadTotalFramesFromMeta', meta_path=rawframes_meta),
            dict(
                clip_len=32,
                frame_interval=2,
                test_mode=True,
                type='SampleAVAFrames'),
            dict(io_backend='disk', type='RawFrameDecode'),
            dict(scale=(
                -1,
                256,
            ), type='Resize'),
            dict(collapse=True, input_format='NCTHW', type='FormatShape'),
            dict(type='PackActionInputs'),
        ],
        proposal_file=
        f'{DATA_ROOT}/annotations/ava_dense_proposals_val.gt.pkl',
        start_index=0,
        test_mode=True,
        timestamp_end=600,
        timestamp_start=0,
        num_classes=3,
        custom_classes=[1, 2],
        type='AVADataset'),
    num_workers=2,
    persistent_workers=True,
    sampler=dict(shuffle=False, type='DefaultSampler'))
val_evaluator = dict(
    ann_file=f'{DATA_ROOT}/annotations/val.csv',
    exclude_file=
    f'{DATA_ROOT}/annotations/ava_val_excluded_timestamps_v2.2.csv',
    label_file=
    f'{DATA_ROOT}/annotations/ava_action_list_v2.2_for_activitynet_2019.pbtxt',
    num_classes=3,
    custom_classes=[1, 2],
    type='AVAMetric')
val_pipeline = [
    dict(type='LoadTotalFramesFromMeta', meta_path=rawframes_meta),
    dict(
        clip_len=32, frame_interval=2, test_mode=True, type='SampleAVAFrames'),
    dict(io_backend='disk', type='RawFrameDecode'),
    dict(scale=(
        -1,
        256,
    ), type='Resize'),
    dict(collapse=True, input_format='NCTHW', type='FormatShape'),
    dict(type='PackActionInputs'),
]
vis_backends = [  # 可视化后端：本地 JSON + TensorBoard event files
    dict(type='LocalVisBackend'),
    dict(type='TensorboardVisBackend'),
]
visualizer = dict(
    type='ActionVisualizer',
    vis_backends=[
        dict(type='LocalVisBackend'),
        dict(type='TensorboardVisBackend'),
    ])
work_dir = './work_dirs/slowfast_r50_pigava_no_base_full'  # 输出目录（日志/ckpt/vis_data）


